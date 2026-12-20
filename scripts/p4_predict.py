"""
[수정] 최종 모델로 처음 보는 영상을 예측하고 3D 화면으로 확인  (▶ Run)

  1) 테스트 영상 3개(학습에 쓰지 않은 05번)를 모두 예측해서 표로 출력
  2) SHOW 에 적은 영상을 브라우저 3D 화면으로 재생 (http://localhost:8080)
     화면 오른쪽에 지금 순간의 예측 동작과 확신도가 함께 바뀐다. 끝낼 때는 터미널에서 Ctrl+C

제공된 코드에서 바꾼 것
  - 테니스 예제 파일 1개 대신 테스트 영상을 모두 예측
  - 최종 모델(final_mlp.pth)과 같은 입력 만들기: 2초(60프레임) 조각, 정면 맞춤, 후처리 없는 좌표
  - 영상 전체의 답뿐 아니라 시간에 따른 예측을 표시 (어느 순간에 틀리는지 보기 위해)
"""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP
from f3_experiments import to_feature

# ------------------------------------------------------------
# 설정
# ------------------------------------------------------------
MODEL_PATH = ROOT / "checkpoints" / "final_mlp.pth"     # 베이스라인을 보려면 "baseline_mlp.pth"
INPUTS = ["deadlift_05", "lunge_05", "squat_clean_05a", "squat_clean_05b", "squat_clean_05c", "squat_clean_05d"]
SHOW = "deadlift_05"                                     # 3D 화면으로 볼 영상. 표만 보려면 None
SAVE_UNITY_CSV = False                                   # True 면 Unity 용 CSV 를 data/output 에 저장

FPS = 30
STRIDE = 15


def load_motion(name, version="raw"):
    """관절 좌표 (T, 33, 3). 최종 모델은 후처리하지 않은 raw, 베이스라인은 refined 를 사용"""
    return np.load(ROOT / "data" / "processed" / f"{name}_{version}.npy")


def load_model(path):
    """저장된 모델과 그때의 설정을 함께 불러옴"""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = ActionMLP(input_size=cfg["seq"] * 99, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg, ckpt["classes"]


def predict_clips(model, cfg, motion):
    """(T, 33, 3) → 조각마다 클래스 확률 (조각 수, 3)"""
    seq = cfg["seq"]
    clips = [to_feature(motion[s:s + seq], cfg["feature"]) for s in range(0, len(motion) - seq + 1, STRIDE)]
    if not clips:
        raise ValueError(f"영상이 너무 짧습니다: {len(motion)}프레임 (최소 {seq}프레임)")
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(np.asarray(clips, np.float32))), dim=1).numpy()


def clip_of_frame(t, n_clips, seq):
    """프레임 t 에서 보여 줄 조각 = 가운데가 t 와 가장 가까운 조각"""
    return int(np.clip(round((t - seq / 2) / STRIDE), 0, n_clips - 1))


def export_unity_csv(motion, output_path):
    """motion: (T, 33, 3) → Unity 에서 읽는 CSV (제공된 코드와 같은 형식)"""
    T, J, _ = motion.shape
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                       "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(), "visibility": 1.0})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Unity CSV saved: {output_path}")


def show_3d(name, motion, prob, seq, classes):
    from utils.viser_test import PoseViser
    vis = PoseViser(fps=FPS)
    gui = vis.server.gui
    gui.add_text("영상", initial_value=name, disabled=True)
    now = gui.add_text("지금 예측", initial_value="", disabled=True)
    conf = gui.add_number("확신도", initial_value=0.0, disabled=True)
    total = prob.mean(0)
    gui.add_text("영상 전체의 답", initial_value=f"{classes[total.argmax()]} ({total.max():.2f})", disabled=True)
    view = motion - [0, motion[:, [31, 32], 1].min(), 0]        # 바닥 위에 서 있게 보이도록 높이만 옮김 (예측에는 쓰지 않음)
    print(f"3D 화면: http://localhost:{vis.server.get_port()}   (끝내기: Ctrl+C)")
    try:
        while True:
            for t in range(len(view)):
                p = prob[clip_of_frame(t, len(prob), seq)]
                now.value, conf.value = classes[p.argmax()], round(float(p.max()), 2)
                vis._update_frame(view[t])
                time.sleep(1 / FPS)
    except KeyboardInterrupt:
        print("종료")


def main():
    model, cfg, classes = load_model(MODEL_PATH)
    print(f"모델: {MODEL_PATH.name}   입력: {cfg['seq']}프레임 × 99\n")

    probs = {n: predict_clips(model, cfg, load_motion(n, cfg["version"])) for n in INPUTS}
    rows = []
    for source in sorted({n if n[-1].isdigit() else n[:-1] for n in INPUTS}):
        p = np.concatenate([probs[n] for n in INPUTS if n.startswith(source)])      # 같은 원본에서 자른 구간은 합쳐서 평균
        answer, pred = source.rsplit("_", 1)[0], classes[p.mean(0).argmax()]
        rows.append({"영상": source, "정답": answer, "예측": pred, "결과": "O" if answer == pred else "X",
                     **{c: round(float(v), 3) for c, v in zip(classes, p.mean(0))},
                     "맞힌 조각": f"{(p.argmax(1) == classes.index(answer)).sum()}/{len(p)}" if answer in classes else "-"})
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print(pd.DataFrame(rows).to_string(index=False))

    if SAVE_UNITY_CSV:
        for n in INPUTS:
            export_unity_csv(load_motion(n, "target"), ROOT / "data" / "output" / f"{n}_{classes[probs[n].mean(0).argmax()]}.csv")
    if SHOW:
        show_3d(SHOW, load_motion(SHOW, cfg["version"]), probs[SHOW], cfg["seq"], classes)


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
