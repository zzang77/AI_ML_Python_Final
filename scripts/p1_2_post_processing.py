import os
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


# [수정] 좌우 반전 (왼발 차기 → 오른발 차기)
# MediaPipe 33개 관절 중 왼쪽/오른쪽 짝 (왼쪽 번호, 오른쪽 번호)
LR_PAIRS = [
    (1, 4), (2, 5), (3, 6),        # 눈 안쪽, 눈, 눈 바깥쪽
    (7, 8), (9, 10),               # 귀, 입꼬리
    (11, 12), (13, 14), (15, 16),  # 어깨, 팔꿈치, 손목
    (17, 18), (19, 20), (21, 22),  # 새끼손가락, 검지, 엄지
    (23, 24), (25, 26), (27, 28),  # 골반, 무릎, 발목
    (29, 30), (31, 32),            # 발뒤꿈치, 발끝
]


def mirror_left_right(seq):
    """
    seq: (T,33,3)
    거울에 비친 모습으로 바꾼다.
      1) x 좌표 부호를 뒤집는다 (좌우 위치 반전)
      2) 왼쪽 관절과 오른쪽 관절의 번호를 서로 바꾼다
         (1만 하면 '왼발' 이름표가 붙은 점이 오른쪽에 가 있게 되므로)
    """
    out = seq.copy()
    out[:, :, 0] *= -1
    perm = list(range(seq.shape[1]))
    for left, right in LR_PAIRS:
        perm[left], perm[right] = right, left
    return out[:, perm, :]


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # [수정] 1-1) 왼발로 찬 영상(이름이 _L 로 끝남)은 좌우 반전
        #            → 모든 영상을 '오른발 차기' 기준으로 통일
        # ---------------------------------------
        seq = raw_seq
        if base.endswith("_L"):
            seq = mirror_left_right(raw_seq)
            print(f"Mirrored (left → right) → {base}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    # [수정] 어느 폴더에서 실행해도 되도록 저장 경로(OUT_DIR) 기준으로 불러옴, 30fps 영상에 맞춰 fps=30
    vis = PoseViser(fps=30)
    raw = np.load(os.path.join(OUT_DIR, f"{base}_target.npy"))
    print(raw.shape)
    # [수정] Viser 는 끝나지 않고 계속 재생되므로 안내 문구 추가
    print(f"\n[Viser] {base} 보정 결과 재생 중 → 브라우저에서 http://localhost:8080 접속")
    print("[Viser] 다 봤으면 이 터미널에서 Ctrl+C 를 눌러 종료한 뒤 다음 단계를 실행하세요.\n")
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
