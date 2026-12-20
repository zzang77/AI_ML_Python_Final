"""
[기말 1단계] 영상 → 동작 구간 자르기 → 3D 키포인트 → 후처리 → 클래스 폴더 정리  (▶ Run 한 번으로 실행)

data/raw_keypoints/<이름>.npz 가 이미 있으면 1), 2) 를 건너뛴다.
GitHub 저장소에는 영상 대신 이 npz 를 올렸으므로, 영상이 없어도 이 파일부터 실행할 수 있다.

하는 일 (함수는 모두 기존 p1, p1_2, p1_3 것을 불러서 사용)
  1) data/downloads/<원본>.mp4 에서 동작 구간만 자르고 30fps 로 맞춤      (p1 의 trim_video)
  2) MediaPipe 로 33개 관절의 3D 좌표 추출                              (p1 의 extract_3d_keypoints)
  3) 높이 보정(p1_2) + 다리 뒤바뀜·튀는 값·스무딩·뼈 길이 보정(p1_3)
  4) 학습용은 data/raw_keypoints/<클래스>/, 테스트용은 data/test_keypoints/<클래스>/ 에 저장
     → 다음 단계: p2_create_dataset.py → p3_train_mlp.py → f2_evaluate_test.py

이름 규칙: squat_clean_03a, squat_clean_03b = 같은 원본 영상(03)에서 자른 두 구간
          같은 원본은 p2 에서 항상 같은 쪽(학습 또는 검증)에만 들어간다.
"""
import importlib
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

for stream in (sys.stdout, sys.stderr):      # 이모지 출력 때문에 멈추지 않게
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# ------------------------------------------------------------
# 설정
# ------------------------------------------------------------
VERSION = "refined"        # 클래스 폴더에 넣을 데이터: "raw"(보정 없음) / "target"(높이 보정) / "refined"(전체 후처리)
TEST_VIDEOS = ["squat_clean_05", "lunge_05", "deadlift_05"]   # 학습에 절대 쓰지 않는 영상 (클래스마다 마지막 번호, 결과를 보기 전에 정함)
WORKERS = 8

# 원본 영상 주소
SOURCES = {
    "squat_clean_01": "https://www.youtube.com/shorts/7fHb7lDvUHI",
    "squat_clean_02": "https://www.youtube.com/shorts/Yohb8FOHwAA",
    "squat_clean_03": "https://www.youtube.com/watch?v=bEIaRmnhW-w",
    "squat_clean_04": "https://www.youtube.com/shorts/rUE8tA4H92M",
    "squat_clean_05": "https://www.youtube.com/shorts/bo3LFupX-AI",
    "lunge_01": "https://www.youtube.com/watch?v=BvnVtpQkrHE",
    "lunge_02": "https://www.youtube.com/shorts/wkPpcAqvats",
    "lunge_03": "https://www.youtube.com/watch?v=3TM-vVWuLYE",
    "lunge_04": "https://www.youtube.com/watch?v=GA-GIqoOWek",
    "lunge_05": "https://www.youtube.com/shorts/2zveAzT22Uk",
    "deadlift_01": "https://www.youtube.com/watch?v=yPqv3ejnZvc",
    "deadlift_02": "https://www.youtube.com/watch?v=1ZXobu7JvvE",
    "deadlift_03": "https://www.youtube.com/shorts/HNH_5x0YQ1o",
    "deadlift_04": "https://www.youtube.com/shorts/g5u75sgpn04",
    "deadlift_05": "https://www.youtube.com/shorts/6rIn__PHAYQ",
}

# 동작 구간: "저장 이름": (시작 초, 끝 초)
CLIPS = {
    "squat_clean_01":  (0.3, 7.6),     # 클린 1회 + 프론트 스쿼트 1회
    "squat_clean_02a": (0.0, 3.6),     # 5~21초는 데드리프트·하이풀·파워클린 연습이라 제외
    "squat_clean_02b": (21.9, 25.2),
    "squat_clean_03a": (4.9, 8.2),     # 바벨을 잡고 멈춰 있는 시간 제외
    "squat_clean_03b": (12.9, 16.0),
    "squat_clean_04a": (22.2, 26.6),   # 앞뒤의 걸어 들어오고 나가는 장면 제외
    "squat_clean_04b": (30.3, 34.8),
    "squat_clean_04c": (42.3, 46.6),
    "squat_clean_05a": (0.0, 3.8),     # 반복마다 화면이 끊기므로 반복 단위로 자름
    "squat_clean_05b": (4.4, 7.8),
    "squat_clean_05c": (8.0, 11.9),
    "squat_clean_05d": (12.4, 16.3),
    "lunge_01":  (9.8, 18.0),          # 앞부분 제목 화면과 멈춘 자세 제외
    "lunge_02":  (0.4, 9.0),
    "lunge_03":  (11.5, 23.5),         # 40초 중 12초만 사용 (한 영상이 너무 많아지지 않게)
    "lunge_04a": (9.6, 17.3),          # 옆모습
    "lunge_04b": (19.0, 28.3),         # 앞모습
    "lunge_05":  (1.0, 12.2),
    "deadlift_01": (2.2, 13.6),        # 바벨 없이 서 있는 앞뒤 장면 제외
    "deadlift_02a": (0.9, 5.1),        # 대각선 앞 1회
    "deadlift_02b": (6.1, 11.4),       # 정면 1회 (뒤는 같은 동작의 반복이라 제외, 한 영상에 치우치지 않게)
    "deadlift_03": (4.2, 8.7),
    "deadlift_04": (3.4, 11.0),
    "deadlift_05": (0.0, 11.7),
}

DOWNLOAD_DIR = ROOT / "data" / "downloads"
VIDEO_DIR = ROOT / "data" / "raw_videos"
NPZ_DIR = ROOT / "data" / "raw_keypoints"
PROCESSED_DIR = ROOT / "data" / "processed"
TEST_DIR = ROOT / "data" / "test_keypoints"


def source_of(name):
    """squat_clean_03a → squat_clean_03 (같은 원본 영상인지 확인하는 이름)"""
    return name[:-1] if name[-1].isalpha() and name[-2].isdigit() else name


def class_of(name):
    """squat_clean_03a → squat_clean"""
    return source_of(name).rsplit("_", 1)[0]


def refine(raw, name, p13):
    """p1_3 과 같은 순서: A 다리 뒤바뀜·튀는 값 → D 믿을 수 없는 다리 채우기 → B 스무딩 → C 뼈 길이 고정 → 높이 보정"""
    vis, off = p13.load_reliability(name, len(raw))
    seq, swapped = p13.fix_leg_swaps(raw)
    seq, n_spikes = p13.remove_spikes(seq)
    low_vis = vis < p13.VIS_THRESHOLD
    unreliable = low_vis | off if off is not None else low_vis
    reliable = ~unreliable
    for bone_pair in p13.BONE_PAIRS:             # 왼쪽·오른쪽 모두 거의 안 보인 뼈는 전체 프레임으로 길이를 계산
        if not any((reliable[:, a] & reliable[:, b]).sum() >= 30 or reliable[:, [a, b]].mean() >= 0.5
                   for a, b in bone_pair):
            for a, b in bone_pair:
                reliable[:, [a, b]] = True
    lengths = p13.reference_bone_lengths(seq, reliable)
    seq, _, _ = p13.fill_unreliable(seq, unreliable, method="donor", vis_ok=~low_vis)
    seq = p13.smooth_by_visibility(seq, vis)[0]
    seq = p13.fix_bone_lengths(seq, lengths)
    legs = p13.LEFT_LEG + p13.RIGHT_LEG
    info = {"다리 뒤바뀜 프레임": len(swapped), "튀는 값": n_spikes,
            "다리 visibility 평균": float(vis[:, legs].mean()),
            "믿을 수 없는 다리 값(%)": 100 * float(unreliable[:, legs].mean())}
    return p13.create_height_corrected_target(seq), info


def to_30fps(video, npz):
    """30fps 보다 느린 영상(deadlift_02 는 24fps)은 좌표를 이어서 30fps 간격으로 맞춤 → 모든 영상에서 30프레임 = 1초"""
    import cv2
    fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS)
    if fps >= 29:
        return
    z = np.load(npz, allow_pickle=True)
    data, image = z["data"].reshape(-1, 33, 6), z["image"].reshape(-1, 33, 2)
    old = data[:, 0, 0] / fps                                  # 각 프레임의 실제 시각(초)
    new = np.arange(old[0], old[-1] + 1e-9, 1 / 30)
    lerp = lambda a: np.stack([np.interp(new, old, c) for c in a.reshape(len(a), -1).T], 1).reshape(len(new), *a.shape[1:])
    data, image = lerp(data), lerp(image)
    data[:, :, 0] = np.arange(len(new))[:, None]
    np.savez(npz, data=data.reshape(-1, 6), image=image.reshape(-1, 2))


def process(job):
    name, src, start, end = job
    p12 = importlib.import_module("p1_2_post_processing")
    p13 = importlib.import_module("p1_3_extra_post_processing")
    src_path = DOWNLOAD_DIR / f"{src}.mp4"
    video, npz = VIDEO_DIR / f"{name}.mp4", NPZ_DIR / f"{name}.npz"
    if not npz.exists():                         # 저장된 좌표가 없을 때만 영상에서 추출
        if not src_path.exists():
            return name, None
        p1 = importlib.import_module("p1_create_raw_keypoints")
        if not video.exists():
            p1.trim_video(str(src_path), str(video), start, end)
        # 영상마다 새 추적기를 사용 (앞 영상에서 추적하던 사람 정보가 넘어오지 않게)
        p1.pose_model = p1.mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                        enable_segmentation=False, min_detection_confidence=0.5,
                                        min_tracking_confidence=0.5)
        p1.extract_3d_keypoints(str(video), str(NPZ_DIR), name)
        to_30fps(video, npz)
    raw = p12.load_raw_keypoints(str(npz))
    refined, info = refine(raw, name, p13)
    np.save(PROCESSED_DIR / f"{name}_raw.npy", raw)
    np.save(PROCESSED_DIR / f"{name}_target.npy", p12.create_height_corrected_target(raw))
    np.save(PROCESSED_DIR / f"{name}_refined.npy", refined)
    info = {"프레임": len(raw), "1초 조각": max(0, (len(raw) - 30) // 15 + 1), **info}
    return name, info


def main():
    import pandas as pd
    for d in (VIDEO_DIR, NPZ_DIR, PROCESSED_DIR, TEST_DIR, ROOT / "results"):
        d.mkdir(parents=True, exist_ok=True)
    jobs = [(name, source_of(name), s, e) for name, (s, e) in CLIPS.items()]
    with Pool(WORKERS) as pool:
        done = pool.map(process, jobs, chunksize=1)

    rows = []
    for name, info in done:
        if info is None:
            print(f"⚠ 저장된 좌표와 원본 영상이 모두 없음 → 건너뜀: {name}  ({SOURCES[source_of(name)]})")
            continue
        rows.append({"이름": name, "클래스": class_of(name), "원본 영상": source_of(name),
                     "용도": "test" if source_of(name) in TEST_VIDEOS else "train",
                     "구간(초)": f"{CLIPS[name][0]}~{CLIPS[name][1]}", **info, "주소": SOURCES[source_of(name)]})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(ROOT / "results" / "dataset_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
    print(table.drop(columns=["주소"]).to_string(index=False))

    # 클래스 폴더 새로 만들기 (예전 파일이 섞이지 않게 이 스크립트가 만든 세 폴더만 지우고 다시 채움)
    for cls in sorted(set(table["클래스"])):
        for base in (NPZ_DIR, TEST_DIR):
            shutil.rmtree(base / cls, ignore_errors=True)
            (base / cls).mkdir(parents=True)
    for r in rows:
        base = TEST_DIR if r["용도"] == "test" else NPZ_DIR
        shutil.copy(PROCESSED_DIR / f"{r['이름']}_{VERSION}.npy", base / r["클래스"] / f"{r['이름']}.npy")
    print("\n[클래스별 합계]")
    print(table.groupby(["클래스", "용도"]).agg(원본영상=("원본 영상", "nunique"), 조각=("1초 조각", "sum")).to_string())


if __name__ == "__main__":
    main()
