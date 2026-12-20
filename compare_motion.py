"""
후처리 전(raw)과 후(target) 모션 데이터를 숫자와 그래프로 비교한다.

실행 (final_project 폴더에서):
    python compare_motion.py

입력: data/processed/*_raw.npy, *_target.npy   (p1_2_post_processing.py 결과)
      data/raw_keypoints/**/*.npz              (빠진 프레임 확인용)
      data/raw_videos/**/*.mp4                 (있으면 영상 프레임 수 확인)
출력: data/analysis/metrics.csv               (영상별 비교 표)
      data/analysis/<이름>_height.png          (높이 그래프)
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "data", "analysis")
os.makedirs(OUT_DIR, exist_ok=True)

# MediaPipe BlazePose 관절 번호
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_TOE, R_TOE = 31, 32


def frame_info(name):
    """npz 에 저장된 frame 번호로 빠진 프레임 수를 구한다. (영상이 있으면 영상 프레임 수도)"""
    info = {"영상 프레임 수": np.nan, "검출된 프레임 수": np.nan, "빠진 프레임 수": np.nan}

    npz = glob.glob(os.path.join(RAW_KEYPOINTS_DIR, "**", f"{name}.npz"), recursive=True)
    if npz:
        data = np.load(npz[0], allow_pickle=True)["data"]
        frames = np.unique(data[:, 0].astype(int))
        info["검출된 프레임 수"] = len(frames)
        info["빠진 프레임 수"] = int(frames.max() + 1 - len(frames))  # 중간과 앞부분에서 빠진 프레임

    videos = glob.glob(os.path.join(VIDEO_DIR, "**", f"{name}.*"), recursive=True)
    if videos:
        try:
            import cv2
            cap = cv2.VideoCapture(videos[0])
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if n > 0:
                info["영상 프레임 수"] = n
                info["빠진 프레임 수"] = n - info["검출된 프레임 수"]  # 영상 전체 기준으로 다시 계산
        except ImportError:
            pass
    return info


def metrics(seq):
    """seq: (T, 33, 3) 한 영상의 모션에서 비교 지표를 계산한다."""
    y = seq[:, :, 1]
    foot = np.minimum(seq[:, L_TOE, 1], seq[:, R_TOE, 1])     # 프레임마다 낮은 발끝 높이
    hip = (seq[:, L_HIP] + seq[:, R_HIP]) / 2                 # 골반 중심
    acc = seq[2:] - 2 * seq[1:-1] + seq[:-2]                   # 프레임 간 가속도
    hip_acc = hip[2:] - 2 * hip[1:-1] + hip[:-2]
    shin = np.concatenate([
        np.linalg.norm(seq[:, L_KNEE] - seq[:, L_ANKLE], axis=1),
        np.linalg.norm(seq[:, R_KNEE] - seq[:, R_ANKLE], axis=1),
    ])
    return {
        "바닥 아래 프레임 비율(%)": 100 * np.mean((y < -1e-6).any(axis=1)),
        "낮은 발끝 평균 높이(m)": foot.mean(),
        "골반 높이 변화 범위(m)": hip[:, 1].max() - hip[:, 1].min(),
        "전체 관절 떨림(mm)": 1000 * np.linalg.norm(acc, axis=2).mean(),
        "골반 떨림(mm)": 1000 * np.linalg.norm(hip_acc, axis=1).mean(),
        "정강이 길이 변동(%)": 100 * shin.std() / shin.mean(),
    }


def clamp_ratio(raw):
    """p1_2 의 clamp(바닥 아래 → 0)로 값이 바뀐 관절의 비율(%)"""
    foot = np.minimum(raw[:, L_TOE, 1], raw[:, R_TOE, 1])
    shifted = raw[:, :, 1] - foot[:, None]
    return 100 * np.mean(shifted < -1e-6)


def plot_heights(name, raw, target):
    """골반 중심과 양발끝의 높이(y)를 시간에 따라 그린다. 위: raw, 아래: target"""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    for ax, seq, title in [(axes[0], raw, "Raw (MediaPipe)"), (axes[1], target, "Height-corrected (p1_2)")]:
        hip_y = (seq[:, L_HIP, 1] + seq[:, R_HIP, 1]) / 2
        ax.plot(hip_y, color="black", label="Hip center")
        ax.plot(seq[:, L_TOE, 1], color="tab:blue", label="Left toe")
        ax.plot(seq[:, R_TOE, 1], color="tab:orange", label="Right toe")
        ax.axhline(0, color="gray", linestyle="--", linewidth=1, label="Ground (y = 0)")
        ax.set_title(title)
        ax.set_ylabel("Height y (m)")
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("Frame")
    fig.suptitle(name)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"{name}_height.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main():
    targets = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_target.npy")))
    if not targets:
        print("data/processed 에 _target.npy 가 없습니다. p1_2_post_processing.py 를 먼저 실행하세요.")
        return

    rows = []
    for t_path in targets:
        name = os.path.basename(t_path)[: -len("_target.npy")]
        raw = np.load(os.path.join(PROCESSED_DIR, f"{name}_raw.npy"))
        target = np.load(t_path)

        info = frame_info(name)
        m_raw, m_tgt = metrics(raw), metrics(target)
        for label, m in [("raw", m_raw), ("target", m_tgt)]:
            row = {"영상": name, "데이터": label, **info, **m}
            row["clamp 된 관절 비율(%)"] = clamp_ratio(raw) if label == "target" else 0.0
            rows.append(row)

        print(f"그래프 저장: {plot_heights(name, raw, target)}")

    df = pd.DataFrame(rows).round(3)
    out = os.path.join(OUT_DIR, "metrics.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")  # 엑셀에서 한글이 깨지지 않게

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print(df.to_string(index=False))
    print(f"\n표 저장: {out}")


if __name__ == "__main__":
    main()
