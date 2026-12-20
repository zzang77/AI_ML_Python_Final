"""
[기말 12단계] 서술형 평가 이후 추가: 유니티 시각화용 파일 만들기  (▶ Run)

왜 만들었나: 점과 선으로만 그린 골격은 몸의 앞과 뒤가 헷갈린다. 3D 모션 과제처럼 유니티의 사람 모델에
            관절 좌표를 입히면 얼굴과 발끝이 보여서 어느 쪽을 보는지 바로 알 수 있다.
            이것으로 (1) 정면 맞춤이 실제로 모든 영상을 같은 방향으로 돌려 놓는지, (2) 틀린 장면이 어떤 자세인지 확인했다.

하는 일
  1) 관절 좌표를 유니티가 읽는 CSV 로 저장 (3D 모션 과제와 같은 형식: frame, landmark, x, y, z, visibility)
       data/unity_csv/original/<이름>.csv   영상에 찍힌 방향 그대로
       data/unity_csv/front/<이름>.csv      모델에 넣기 전에 하는 '정면 맞춤'을 한 뒤
  2) 프레임마다 모델이 예측한 동작과 확률을 저장: <이름>_pred.csv
     (유튜브 테스트 영상 18개의 모든 구간과, f8_predict_my_video.py 로 좌표를 뽑아 둔 직접 찍은 테스트 영상)
  3) 유니티 프로젝트가 있으면 Assets/StreamingAssets/FinalDemo 로 복사 → FinalDemo 장면에서 ▶ 를 누르면 재생된다
  4) 유니티가 설치되어 있으면 창을 띄우지 않고 실행해서 프레임 그림을 저장 (RENDER = True 일 때)
       data/unity_frames/original/<이름>/00000.jpg ...,  data/unity_frames/front/<이름>/00000.jpg ...
     이 그림은 f7_demo_video.py (데모 영상)와 f11_more_figures.py (보고서 그림)에서 사용한다.
유니티 쪽 코드는 저장소의 unity/ 폴더에 있다 (유니티 프로젝트의 Assets 폴더에 넣어 사용).
"""
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import f1_prepare_data as f1
import f3_experiments as f
import f7_demo_video as f7
import f9_add_videos as f9
import f10_more_experiments as f10
import p4_predict as p4

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR, FRAME_DIR = ROOT / "data" / "unity_csv", ROOT / "data" / "unity_frames"
MODEL = ROOT / "checkpoints" / "final26_mlp.pth"                              # 학습 영상 26개로 학습한 모델 (f10 이 저장)
UNITY_PROJECT = ROOT.parent.parent / "AI_ML_Unity_Final" / "UnityProject"     # 3D 모션 과제의 유니티 프로젝트
RENDER = True              # 유니티로 프레임 그림까지 만들기 (유니티가 없으면 자동으로 건너뜀)
SIZE = 480                 # 그림 한 변의 크기(픽셀)
FRONT_YAW = 220            # 정면 맞춤 뒤의 좌표를 보는 카메라 방향(도). 모든 영상에 같은 값을 쓴다
# 예측을 붙여 내보낼 영상: 학습에 쓰지 않은 테스트 영상 18개의 모든 구간과 직접 찍은 테스트 영상 (my_names)
TEST_SOURCES = sorted(f1.TEST_VIDEOS) + f9.NEW_TEST
# 그림 비교용으로만 내보내는 학습 영상 (보는 방향이 서로 다른 것, 손을 가슴에 모은 런지)
EXAMPLES = ["lunge_01", "lunge_03", "lunge_11", "squat_clean_13"]


def names_of(sources):
    return [n for n in list(f1.CLIPS) + list(f9.NEW_CLIPS)
            if f1.source_of(n) in sources and (ROOT / "data" / "processed" / f"{n}_raw.npy").exists()]


def my_names():
    """직접 찍은 테스트 영상 (f8_predict_my_video.py 가 좌표를 뽑아 둔 것)"""
    return [n for n in f7.my_names() if all((ROOT / "data" / "processed" / f"{n}_{v}.npy").exists() for v in ("raw", "target"))]


def front_angle(raw):
    """정면 맞춤의 회전 각도 (f3.to_feature 의 'align' 과 같은 계산). 영상 전체에 한 각도를 쓴다"""
    hip = (raw[:, 24] - raw[:, 23]).mean(0)
    return np.arctan2(hip[2], hip[0])


def write_motion(motion, path):
    T, J, _ = motion.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                  "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
                  "visibility": 1.0}).to_csv(path, index=False)


def write_pred(name, raw, model, cfg, classes, path):
    """프레임 t 의 예측 = 가운데가 t 와 가장 가까운 2초 조각의 예측 (데모 영상과 같은 규칙). 조각의 확률은 앞뒤 2개 조각과 평균한다 (실험 9)"""
    truth = f1.class_of(name)
    if len(raw) < cfg["seq"]:
        return None
    prob = f10.average_neighbors(p4.predict_clips(model, cfg, raw))
    rows = prob[[p4.clip_of_frame(t, len(prob), cfg["seq"]) for t in range(len(raw))]]
    t = pd.DataFrame(rows, columns=[f"p_{c}" for c in classes]).round(4)
    t.insert(0, "pred", [classes[i] for i in rows.argmax(1)])
    t.insert(0, "frame", range(len(raw)))
    t["truth"] = truth
    t.to_csv(path, index=False)
    return float((t["pred"] == truth).mean())


def export():
    model, cfg, classes = p4.load_model(MODEL)
    rows, mine = [], my_names()
    for name in names_of(set(TEST_SOURCES) | set(EXAMPLES)) + mine:
        raw = p4.load_motion(name, "raw").reshape(-1, 33, 3)
        target = p4.load_motion(name, "target").reshape(-1, 33, 3)     # 발이 바닥에 닿도록 높이만 옮긴 좌표 (그리기용)
        angle = front_angle(raw)
        write_motion(target, CSV_DIR / "original" / f"{name}.csv")
        write_motion(f.rotate_y(target, angle), CSV_DIR / "front" / f"{name}.csv")
        acc = None
        if f1.source_of(name) in TEST_SOURCES or name in mine:           # 학습에 쓴 영상에는 예측을 붙이지 않는다
            for kind in ("original", "front"):
                acc = write_pred(name, raw, model, cfg, classes, CSV_DIR / kind / f"{name}_pred.csv")
        rows.append({"이름": name, "프레임": len(raw), "정면 맞춤 회전(도)": round(float(np.degrees(angle)), 1),
                     "맞힌 프레임 비율": acc if acc is None else round(acc, 3)})
    table = pd.DataFrame(rows)
    table.to_csv(CSV_DIR / "list.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"\nCSV 저장: {CSV_DIR}")


def copy_to_unity():
    """유니티에서 ▶ 로 재생할 파일: 테스트 영상의 원래 방향 CSV 와 예측"""
    if not (UNITY_PROJECT / "Assets").exists():
        print(f"유니티 프로젝트가 없어 복사를 건너뜀: {UNITY_PROJECT}")
        return
    dst = UNITY_PROJECT / "Assets" / "StreamingAssets" / "FinalDemo"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("*.csv"):
        old.unlink()
    n = 0
    for name in names_of(TEST_SOURCES) + my_names():
        for file in (f"{name}.csv", f"{name}_pred.csv"):
            if (CSV_DIR / "original" / file).exists():
                shutil.copy2(CSV_DIR / "original" / file, dst / file)
                n += 1
    print(f"유니티 프로젝트로 복사: {n}개 파일 → {dst}")


def unity_exe():
    """유니티 프로젝트가 쓰는 버전의 Unity.exe 를 찾음"""
    version = ""
    v = UNITY_PROJECT / "ProjectSettings" / "ProjectVersion.txt"
    if v.exists():
        version = v.read_text(encoding="utf-8").split("m_EditorVersion:")[1].split()[0]
    for base in (Path("C:/Program Files/Unity/Hub/Editor"), Path("/Applications/Unity/Hub/Editor")):
        for exe in sorted(base.glob(f"{version or '*'}/Editor/Unity.exe")) + sorted(base.glob(f"{version or '*'}/Unity.app/Contents/MacOS/Unity")):
            return exe
    return None


def render(kind, yaw):
    exe = unity_exe()
    if exe is None or not (UNITY_PROJECT / "Assets" / "Editor" / "FinalAvatarRender.cs").exists():
        print("유니티(또는 FinalAvatarRender.cs)가 없어 그림 만들기를 건너뜀. CSV 는 유니티에서 직접 재생할 수 있다.")
        return False
    # 새 폴더에 먼저 만들고, 성공했을 때만 전에 만든 그림과 바꾼다 (실패해도 전의 그림이 남도록)
    out, tmp = FRAME_DIR / kind, FRAME_DIR / f"{kind}_new"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    log = FRAME_DIR / f"unity_{kind}.log"
    start = time.time()
    print(f"유니티로 그림을 만드는 중 ({kind}). 창은 뜨지 않고 몇 분 걸린다 ...", flush=True)
    code = subprocess.run([str(exe), "-batchmode", "-projectPath", str(UNITY_PROJECT), "-executeMethod", "FinalAvatarRender.Run",
                           "-csvDir", str(CSV_DIR / kind), "-outDir", str(tmp), "-size", str(SIZE), "-camYaw", str(yaw),
                           "-camPitch", "10", "-camDist", "4.6", "-logFile", str(log), "-quit"]).returncode
    n = sum(1 for _ in tmp.glob("*/*.jpg"))
    print(f"유니티 그림 ({kind}, 카메라 {yaw}도): {n}장, {time.time() - start:.0f}초, 종료 코드 {code}")
    if code != 0 or n == 0:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"  실패. 유니티 창이 열려 있으면 닫고 다시 실행한다. 전에 만든 그림은 그대로 두었다. 기록: {log}")
        return False
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return True


def main():
    export()
    copy_to_unity()
    if RENDER:
        render("original", 0)             # 0도 = 원본 영상을 찍은 카메라의 위치
        render("front", FRONT_YAW)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
