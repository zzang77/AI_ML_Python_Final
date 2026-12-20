r"""
[추가 후처리 - 과제 Bonus]
교수님 높이 보정(p1_2)만으로는 남는 문제를 고친다.

  찾은 문제                                      →  처리
  A. 잘못 잡힌 프레임
     - 왼다리/오른다리 이름이 뒤바뀜               →  다리 뒤바뀜 보정 (주변 0.5초 중앙값 위치에 더 가까운 쪽으로 이름을 맞춤)
     - 몇 프레임만 관절이 엉뚱한 곳으로 튐          →  튀는 값 제거 (주변 중앙값에서 너무 먼 점을 앞뒤 값으로 채움)
  B. 떨림
     - 가려진 팔 등의 떨림                        →  스무딩 (보이는 관절은 5프레임, 거의 안 보이는 관절은 15프레임 평균)
  C. 몸 모양
     - 프레임마다 뼈 길이가 늘었다 줄었다 함          →  뼈 길이 고정 (방향은 그대로, 길이만 영상 전체 중앙값으로)
  D. 화면 밖으로 나가거나 가려진 다리의 꺾임 (MediaPipe 가 보이지 않는 다리를 추측해서 생김)
                                                 →  믿을 수 없는 다리 채우기: '1초 넘게 떨어진 다른 반복'에서
                                                    몸통·반대쪽 다리 자세가 가장 비슷한 5개 프레임의 다리 모양 중앙값을 빌려옴
     (실험) 앞뒤 값을 직선으로 이으면 움직이는 구간에서 다리가 접힘
     (실험) 가장 비슷한 1개만 빌리면 바로 앞 프레임(같이 틀린 추측)을 빌려 꺾임이 그대로 남음
     → 실험들은 비교표에 (실험) 줄로 남김
  그다음 교수님 높이 보정(p1_2 와 같은 함수)을 그대로 적용한다.

실행 (final_project 폴더에서, p1_2_post_processing.py 를 먼저 실행한 뒤):
    python scripts\p1_3_extra_post_processing.py

결과:
  data/processed/<이름>_refined.npy, _refined.csv   추가 보정 결과 (csv 는 Unity 용)
  data/analysis/<이름>_body_parts.csv               부위별 신뢰도(visibility)와 떨림  → 문제 파악(2번)
  data/analysis/<이름>_stages.csv                   단계별 비교표                     → 결과 분석(4번)
  data/analysis/<이름>_smoothing.csv, .png          스무딩 창 크기 비교 실험
  data/analysis/<이름>_refined_height.png           교수님 보정 vs 추가 보정 높이 그래프
  data/analysis/<이름>_bone_length.png              뼈 길이 변화 그래프 (보정 전/후)
  data/analysis/<이름>_frame_<번호>.png              한 프레임의 영상 / 교수님 보정 / 추가 보정 골격 (FRAMES_TO_PLOT)

※ '화면 밖' 프레임 표시에는 p1 이 저장한 2D 화면 위치(npz 의 image)가 필요하다.
  p1_create_raw_keypoints.py 새 버전으로 키포인트를 다시 뽑아야 생긴다. 없으면 visibility 만 쓴다.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
ANALYSIS_DIR = os.path.join(ROOT, "data", "analysis")
os.makedirs(ANALYSIS_DIR, exist_ok=True)

# ------------------------------------------------------------
# 설정 (실험하면서 바꿔 볼 값)
# ------------------------------------------------------------
SWAP_REF_WINDOW = 15      # A 다리 뒤바뀜 판단 기준: 앞뒤 15프레임(0.5초) 중앙값 위치
SWAP_MARGIN = 0.5         # A 바꿔 붙인 쪽 거리가 그대로 둔 쪽의 절반보다 작을 때만 바꿈 (애매하면 안 바꿈)
SPIKE_WINDOW = 5          # A 튀는 값 판단에 쓰는 프레임 수 (자기 자신 포함, 홀수)
SPIKE_THRESHOLD = 0.5     # A 주변 중앙값에서 이 거리(m)보다 멀면 '튀는 값'
#   튀는 값 기준을 너무 빡빡하게 하면 빠른 발차기의 최고점까지 '튀는 값'으로 잘린다.
#   (합성 실험: 5프레임/0.5m 이면 0.27초 만에 끝나는 빠른 발차기의 최고점도 유지,
#    7프레임/0.4m 이면 같은 발차기의 최고점이 0.74m → 0.31m 로 깎임)
VIS_THRESHOLD = 0.5       # B, D visibility 가 이보다 낮으면 '안 보이는' 관절로 봄
USE_FILL = True           # D. 믿을 수 없는 다리 채우기를 최종 결과에 넣을지
#   믿을 수 없는(화면 밖 / visibility 낮음) 다리를 고친다.
#   - 아주 짧은 구간(SHORT_GAP 프레임 이하): 앞뒤 값을 직선으로 이어서 채움
#   - 더 긴 구간: '비슷한 자세 빌려오기' - 같은 영상에서 몸통·반대쪽 다리 자세가 가장 비슷하고
#     그 다리를 믿을 수 있는 프레임을 찾아, 그 프레임의 다리 모양을 가져옴 (같은 동작을 여러 번 반복하는 영상이라 가능)
#     가장 비슷한 프레임도 DONOR_MAX_DIST 보다 다르면 억지로 바꾸지 않고 MediaPipe 값을 둠
#   실험: 긴 구간도 앞뒤 값을 직선으로 이었더니, 다리가 움직이면서 화면을 드나드는 구간에서 다리가 접혔다
SHORT_GAP = 3             # D. 이 프레임 수(0.1초) 이하 구간은 직선으로 이어서 채움
DONOR_MAX_DIST = 0.12     # D. 빌려올 프레임과의 자세 차이(기준 관절들의 평균 거리, m)가 이보다 크면 안 빌려옴
BLEND = 5                 # D. 빌려온 자세로 갑자기 바뀌지 않게, 구간 앞뒤 이 프레임 수에 걸쳐 서서히 섞음
DONOR_K = 5               # D. 가장 비슷한 프레임 몇 개의 다리 모양 중앙값을 쓸지
DONOR_MIN_GAP = 30        # D. 지금 프레임에서 이 프레임 수(1초)보다 가까운 프레임에서는 빌려오지 않음
MERGE_GAP = 3             # D. 믿을 수 없는 구간 사이에 낀 이 프레임 수 이하의 '믿을 수 있는' 프레임도 같이 고침
#   (22.2초처럼 화면 밖 구간 사이에 1프레임만 화면 안으로 잡힌 경우, 그 1프레임도 무릎이 튀어 있었음)
FILL_OFFSCREEN = True     # D. 화면 밖 다리도 고칠지 (visibility 가 높아도 화면 밖이면 MediaPipe 의 추측일 뿐)
#   실험 기록 (사용자 데이터에서 영상과 비교):
#   1) visibility 낮은 프레임만, 가장 비슷한 1개에서 빌림 → 7.2~7.8초 뒷다리 갈고리 모양이 그대로 남음
#      (바로 앞 216프레임에서 빌렸는데, 그 프레임도 화면 밖이라 똑같이 틀린 추측이었음)
#   2) 화면 밖도 고치되 '화면 안' 프레임에서만 빌림 → 준비 자세 뒷다리가 안쪽으로 접힘
#      (뒷다리 발이 화면 안에 들어오는 순간은 덜 뻗은 순간뿐이라)
#   3) 최종: 화면 밖/visibility 낮은 다리를, 1초 넘게 떨어진 다른 반복에서, 비슷한 5개의 중앙값으로 채움
#      + 사이에 낀 1~3프레임도 같이 채움 (MERGE_GAP)
MAX_GAP = 60              # (실험) 직선으로 잇는 구간의 최대 길이 (2초)
MIN_VISIBLE_RATIO = 0.5   # D. 영상의 절반 이상에서 믿을 수 있는 관절만 채움 (거의 안 보이는 관절은 채울 근거가 없음)
SMOOTH_WINDOW = 5         # B 보이는 관절의 이동평균 창 크기 (프레임, 홀수). 1 = 스무딩 안 함
SMOOTH_WINDOW_LOW_VIS = 15  # B 평균 visibility 가 VIS_THRESHOLD 보다 낮은 관절(가려진 팔 등)의 창 크기
SWEEP_WINDOWS = [1, 3, 5, 7, 9, 15]   # 창 크기 비교 실험
USE_BONE_FIX = True       # C. 뼈 길이 고정을 최종 결과에 넣을지 (False 면 스무딩까지가 최종)
FRAMES_TO_PLOT = []       # 골격 그림을 그릴 프레임 번호 (예: [585, 658]). 비어 있으면 보정 전/후 차이가 가장 큰 프레임
FPS = 30
JUMP_THRESHOLD = 0.1      # 한 프레임 사이 골반 높이가 이만큼(m) 넘게 바뀌면 '급변' (30fps 에서 3 m/s)

# MediaPipe BlazePose 관절 번호
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_TOE, R_TOE = 31, 32
LEFT_LEG = [25, 27, 29, 31]    # 무릎, 발목, 뒤꿈치, 발끝
RIGHT_LEG = [26, 28, 30, 32]
BODY_PARTS = {                 # 부위별로 볼 관절
    "왼팔(팔꿈치·손목)": [13, 15],
    "오른팔(팔꿈치·손목)": [14, 16],
    "왼다리(무릎·발목·발끝)": [25, 27, 31],
    "오른다리(무릎·발목·발끝)": [26, 28, 32],
    "몸통(어깨·골반)": [11, 12, 23, 24],
}
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
            (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
# C 뼈: (몸 중심 쪽 관절, 바깥쪽 관절). 몸 중심에서 바깥 순서로 고친다. 왼쪽/오른쪽 같은 뼈끼리 짝.
BONE_PAIRS = [
    ((23, 25), (24, 26)),   # 허벅지
    ((25, 27), (26, 28)),   # 정강이
    ((27, 29), (28, 30)),   # 발목 → 뒤꿈치
    ((27, 31), (28, 32)),   # 발목 → 발끝
    ((11, 13), (12, 14)),   # 위팔
    ((13, 15), (14, 16)),   # 아래팔
]
HAND_POINTS = {15: [17, 19, 21], 16: [18, 20, 22]}   # 손목이 움직이면 손가락 점도 같이 옮김
ARM_BONES = [(11, 13), (12, 14), (13, 15), (14, 16)]
SHIN_BONES = [(25, 27), (26, 28)]


# ------------------------------------------------------------
# p1_2 와 같은 함수 (교수님 제공 높이 보정, 좌우 반전)
# ------------------------------------------------------------
def create_height_corrected_target(raw_seq):
    """p1_2_post_processing.py 의 높이 보정과 동일: 낮은 발끝을 y=0 으로 맞추고 0 아래는 0 으로."""
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, L_TOE, 1], seq[:, R_TOE, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def lr_permutation():
    perm = list(range(33))
    for left, right in LR_PAIRS:
        perm[left], perm[right] = right, left
    return perm


def mirror_left_right(seq):
    """p1_2 와 동일: x 부호를 뒤집고 왼쪽/오른쪽 관절 번호를 바꾼다 (왼발 차기 → 오른발 차기)."""
    out = seq.copy()
    out[:, :, 0] *= -1
    return out[:, lr_permutation(), :]


# ------------------------------------------------------------
# 공통 도구
# ------------------------------------------------------------
def median_filter(seq, window):
    """관절마다 앞뒤 window 프레임의 중앙값 위치"""
    half = window // 2
    padded = np.pad(seq, ((half, half), (0, 0), (0, 0)), mode="edge")
    return np.median(sliding_window_view(padded, window, axis=0), axis=-1)


def smooth(seq, window=SMOOTH_WINDOW):
    """이동평균: 관절 위치를 앞뒤 window 프레임의 평균으로 바꾼다."""
    if window <= 1:
        return seq.copy()
    half = window // 2
    padded = np.pad(seq, ((half, half), (0, 0), (0, 0)), mode="edge")
    return sliding_window_view(padded, window, axis=0).mean(axis=-1)


def bone_length(seq, a, b):
    return np.linalg.norm(seq[:, b] - seq[:, a], axis=1)


# ------------------------------------------------------------
# A. 좌우 다리 뒤바뀜 보정
# ------------------------------------------------------------
def fix_leg_swaps(seq, ref_window=SWAP_REF_WINDOW, margin=SWAP_MARGIN):
    """
    기준 위치 = 앞뒤 ref_window 프레임(0.5초)의 중앙값 위치
      (뒤바뀜은 보통 몇 프레임만 생기므로, 중앙값은 '원래 다리 위치'를 따라간다)
    프레임마다
      그대로 둘 때 거리 = |왼다리 - 기준 왼다리| + |오른다리 - 기준 오른다리|
      바꿔 붙일 때 거리 = |오른다리 - 기준 왼다리| + |왼다리 - 기준 오른다리|
    바꿔 붙인 쪽이 훨씬 가까우면(margin 배 이하) 그 프레임의 왼다리/오른다리 이름을 서로 바꾼다.
      - 바로 앞 프레임과 비교하지 않는 이유: 한 번 잘못 바꾸면 뒤 프레임까지 줄줄이 잘못 바뀐다
        (미리보기 데이터에서 앞 프레임 기준으로 했더니 약 90프레임이 잘못 바뀌었음)
    """
    ref = median_filter(seq, ref_window)
    out = seq.copy()
    swapped = []
    for t in range(len(seq)):
        cur = seq[t]
        keep = (np.linalg.norm(cur[LEFT_LEG] - ref[t, LEFT_LEG], axis=1).sum()
                + np.linalg.norm(cur[RIGHT_LEG] - ref[t, RIGHT_LEG], axis=1).sum())
        swap = (np.linalg.norm(cur[RIGHT_LEG] - ref[t, LEFT_LEG], axis=1).sum()
                + np.linalg.norm(cur[LEFT_LEG] - ref[t, RIGHT_LEG], axis=1).sum())
        if swap < keep * margin:
            out[t, LEFT_LEG] = cur[RIGHT_LEG]
            out[t, RIGHT_LEG] = cur[LEFT_LEG]
            swapped.append(t)
    return out, swapped


# ------------------------------------------------------------
# A. 튀는 값 제거
# ------------------------------------------------------------
def remove_spikes(seq, window=SPIKE_WINDOW, threshold=SPIKE_THRESHOLD):
    """
    관절마다 앞뒤 window 프레임의 중앙값 위치에서 threshold(m) 보다 멀리 떨어진 점을
    '튀는 값'으로 보고, 튀지 않은 앞뒤 프레임 값을 직선으로 이어서(선형 보간) 채운다.
      - 평균 대신 중앙값을 쓰는 이유: 튀는 값이 몇 개 있어도 중앙값은 거의 안 끌려감
    """
    T, J, _ = seq.shape
    is_spike = np.linalg.norm(seq - median_filter(seq, window), axis=2) > threshold   # (T, 33)
    out = seq.copy()
    frames = np.arange(T)
    for j in range(J):
        bad = is_spike[:, j]
        if bad.any() and (~bad).sum() >= 2:
            for c in range(3):
                out[bad, j, c] = np.interp(frames[bad], frames[~bad], seq[~bad, j, c])
    return out, int(is_spike.sum())


# ------------------------------------------------------------
# D. 믿을 수 없는 다리 채우기
# ------------------------------------------------------------
LIMBS = [[25, 27, 29, 31], [26, 28, 30, 32],      # 왼다리, 오른다리 (무릎·발목·뒤꿈치·발끝)
         [13, 15, 17, 19, 21], [14, 16, 18, 20, 22]]  # 왼팔, 오른팔 (팔꿈치·손목·손가락)


LEG_HIP = {tuple(LEFT_LEG): L_HIP, tuple(RIGHT_LEG): R_HIP}
POSE_KEY_JOINTS = [0, 11, 12, 23, 24]        # 자세 비교에 쓰는 관절: 코, 어깨, 골반 (+ 반대쪽 다리)


def close_small_gaps(mask_1d, gap):
    """True 구간 사이에 낀 gap 프레임 이하의 False 를 True 로 (짧게 끊긴 구간을 하나로 이음)"""
    m = mask_1d.copy()
    idx = np.where(m)[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= gap + 1:
            m[a:b] = True
    return m


def runs(mask_1d):
    """True 가 이어진 구간들을 (시작, 끝+1) 로"""
    out, t, T = [], 0, len(mask_1d)
    while t < T:
        if mask_1d[t]:
            start = t
            while t < T and mask_1d[t]:
                t += 1
            out.append((start, t))
        else:
            t += 1
    return out


def fill_linear(seq, joints, start, end):
    """start ~ end-1 프레임의 joints 를 앞뒤 믿을 수 있는 값으로 직선으로 잇는다 (영상 처음/끝이면 가까운 값 복사)"""
    T = len(seq)
    if start == 0:
        return np.repeat(seq[end:end + 1, joints], end - start, axis=0)
    if end == T:
        return np.repeat(seq[start - 1:start, joints], end - start, axis=0)
    w = (np.arange(start, end) - (start - 1)) / (end - (start - 1))
    return (1 - w)[:, None, None] * seq[start - 1, joints] + w[:, None, None] * seq[end, joints]


def fill_unreliable(seq, unreliable, method="donor", vis_ok=None, k=None, min_gap=None):
    """
    unreliable (T, 33): 믿을 수 없는 관절 표시 (화면 밖이거나 visibility 가 낮음)
    다리는 '한 덩어리'로 본다: 무릎·발목·발끝 중 하나라도 믿을 수 없으면 그 프레임의 다리 전체를 고친다.
      (발만 고치고 무릎은 그대로 두면 둘이 서로 다른 곳을 가리켜 다리가 오히려 꺾인다)
    method="donor"  (최종): 짧은 구간은 직선 잇기, 긴 구간은 '비슷한 자세 빌려오기'
                     - 빌려올 수 있는 프레임: 그 다리의 visibility 가 높은 프레임(vis_ok) 중
                       지금 프레임에서 min_gap 프레임(1초) 넘게 떨어진 프레임
                       (바로 앞뒤 프레임은 같은 이유로 똑같이 틀렸을 가능성이 높아서, 다른 반복의 같은 자세에서 빌림)
                     - 가장 비슷한 k 개 프레임의 다리 모양의 '중앙값'을 씀 (한 프레임이 이상해도 영향이 작음)
    method="linear" (실험): 모든 구간(MAX_GAP 이하)을 앞뒤 값 직선 잇기
    팔은 고치지 않는다 (가려진 팔은 영상 내내 안 보여서 빌려올 프레임이 없음 → B에서 강하게 스무딩)
    """
    k = DONOR_K if k is None else k
    min_gap = DONOR_MIN_GAP if min_gap is None else min_gap
    out = seq.copy()
    filled = np.zeros(unreliable.shape, dtype=bool)
    counts = {"직선으로 이은 프레임": 0, "비슷한 자세를 빌려온 프레임": 0, "비슷한 자세가 없어 그대로 둔 프레임": 0}
    for limb, other in [(LEFT_LEG, RIGHT_LEG), (RIGHT_LEG, LEFT_LEG)]:
        low = unreliable[:, limb].any(axis=1)
        if not low.any() or np.mean(~low) < MIN_VISIBLE_RATIO:
            continue
        if method == "donor":
            low = close_small_gaps(low, MERGE_GAP)
        hip = LEG_HIP[tuple(limb)]
        # 비교용 자세: 몸통 + 반대쪽 다리 (골반 중심 기준)
        key = POSE_KEY_JOINTS + other[:3]
        center = (seq[:, L_HIP] + seq[:, R_HIP]) / 2
        feat = seq[:, key] - center[:, None]
        ok = ~low if vis_ok is None else vis_ok[:, limb].all(axis=1)
        donors = np.where(ok)[0]                         # 빌려올 수 있는 프레임 (이 다리가 잘 보이는 프레임)
        shape = seq[:, limb] - seq[:, [hip]]             # 골반 기준 다리 모양
        for start, end in runs(low):
            length = end - start
            if method == "linear" or length <= SHORT_GAP:
                if method == "linear" and length > MAX_GAP:
                    continue
                out[start:end, limb] = fill_linear(seq, limb, start, end)
                filled[start:end, limb] = True
                counts["직선으로 이은 프레임"] += length
                continue
            for t in range(start, end):
                cand = donors[np.abs(donors - t) > min_gap]
                if len(cand) == 0:
                    counts["비슷한 자세가 없어 그대로 둔 프레임"] += 1
                    continue
                dist = np.linalg.norm(feat[cand] - feat[t], axis=2).mean(axis=1)
                order = np.argsort(dist)[:k]
                order = order[dist[order] <= DONOR_MAX_DIST]
                if len(order) == 0:
                    counts["비슷한 자세가 없어 그대로 둔 프레임"] += 1
                    continue
                borrowed = np.median(shape[cand[order]], axis=0) + seq[t, hip]   # 비슷한 k개의 다리 모양 중앙값
                # 구간 앞뒤 BLEND 프레임은 원래 값과 서서히 섞음 (갑자기 휙 바뀌지 않게)
                w = min(1.0, (t - start + 1) / (BLEND + 1), (end - t) / (BLEND + 1))
                out[t, limb] = w * borrowed + (1 - w) * seq[t, limb]
                filled[t, limb] = True
                counts["비슷한 자세를 빌려온 프레임"] += 1
    return out, filled, counts


def frame_ranges(mask_1d):
    """True 인 프레임을 '시작-끝' 구간 문자열로 (예: 34-38, 200-203)"""
    idx = np.where(mask_1d)[0]
    if len(idx) == 0:
        return "없음"
    parts, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i != prev + 1:
            parts.append(f"{start}-{prev}" if start != prev else f"{start}")
            start = i
        prev = i
    parts.append(f"{start}-{prev}" if start != prev else f"{start}")
    return ", ".join(parts)


# ------------------------------------------------------------
# B. 스무딩 (보이는 정도에 따라 창 크기를 다르게)
# ------------------------------------------------------------
def smooth_by_visibility(seq, vis, window=SMOOTH_WINDOW, window_low=SMOOTH_WINDOW_LOW_VIS):
    """
    기본은 window 프레임 이동평균.
    영상 전체에서 평균 visibility 가 VIS_THRESHOLD 보다 낮은 관절(MediaPipe 도 '안 보인다'고 한 관절,
    예: 옆에서 찍을 때 반대쪽 팔)은 window_low 프레임으로 더 강하게 평균한다.
      - 차는 다리처럼 잘 보이는 관절은 작은 창을 유지하므로 발차기 동작은 덜 뭉개진다.
    """
    out = smooth(seq, window)
    low_joints = []
    if vis is not None:
        low_joints = [j for j in range(seq.shape[1]) if vis[:, j].mean() < VIS_THRESHOLD]
        if low_joints:
            out[:, low_joints] = smooth(seq, window_low)[:, low_joints]
    return out, low_joints


# ------------------------------------------------------------
# C. 뼈 길이 고정
# ------------------------------------------------------------
def reference_bone_lengths(seq, reliable):
    """
    뼈마다 기준 길이 = 영상 전체의 중앙값.
      - 사람의 왼쪽/오른쪽 같은 뼈는 길이가 같으므로 왼쪽·오른쪽 값을 합쳐서 하나의 길이를 쓴다.
      - reliable(믿을 수 있는 관절 표시)이 있으면 양 끝 관절을 모두 믿을 수 있는 프레임만 쓴다
        (가려진 팔이나 화면 밖 다리의 잘못 잡힌 길이를 빼기 위해).
    """
    lengths = {}
    for left, right in BONE_PAIRS:
        values = []
        for a, b in (left, right):
            l = bone_length(seq, a, b)
            if reliable is not None:
                ok = reliable[:, a] & reliable[:, b]
                if ok.sum() >= 30:   # 믿을 수 있는 프레임이 1초 이상 있을 때만 그 프레임들로
                    l = l[ok]
                elif reliable[:, [a, b]].mean() < 0.5:
                    continue         # 거의 못 믿는 쪽은 기준 길이 계산에서 뺌
            values.append(l)
        med = float(np.median(np.concatenate(values)))
        lengths[left] = lengths[right] = med
    return lengths


def fix_bone_lengths(seq, lengths):
    """
    몸 중심(골반, 어깨)은 그대로 두고, 바깥쪽 관절을 차례로 다시 놓는다.
      새 위치 = (이미 고친) 안쪽 관절 위치 + 원래 뼈 방향 × 기준 길이
    → 관절 각도(방향)는 그대로, 길이만 일정해진다.
    """
    out = seq.copy()
    for left, right in BONE_PAIRS:
        for a, b in (left, right):
            d = seq[:, b] - seq[:, a]
            u = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
            new_b = out[:, a] + u * lengths[(a, b)]
            if b in HAND_POINTS:
                out[:, HAND_POINTS[b]] += (new_b - out[:, b])[:, None, :]
            out[:, b] = new_b
    return out


# ------------------------------------------------------------
# 비교 지표
# ------------------------------------------------------------
def jitter_mm(seq, joints=None):
    """떨림: 프레임 간 가속도(2차 차분) 크기의 평균 (mm). 실제 빠른 동작도 조금 포함된다."""
    s = seq if joints is None else seq[:, joints]
    acc = s[2:] - 2 * s[1:-1] + s[:-2]
    return 1000 * np.linalg.norm(acc, axis=-1).mean()


def length_variation(seq, bones):
    """뼈 길이 변동(%): 뼈마다 (표준편차 / 평균) 을 구해 평균"""
    return float(np.mean([100 * bone_length(seq, a, b).std() / bone_length(seq, a, b).mean() for a, b in bones]))


def metrics(seq):
    y = seq[:, :, 1]
    hip = (seq[:, L_HIP] + seq[:, R_HIP]) / 2
    return {
        "바닥 아래 프레임 비율(%)": 100 * np.mean((y < -1e-6).any(axis=1)),
        "골반 높이 변화 범위(m)": hip[:, 1].max() - hip[:, 1].min(),
        "골반 급변 프레임 수": int(np.sum(np.abs(np.diff(hip[:, 1])) > JUMP_THRESHOLD)),
        "골반 떨림(mm)": jitter_mm(hip[:, None]),
        "전체 관절 떨림(mm)": jitter_mm(seq),
        "왼팔 떨림(mm)": jitter_mm(seq, BODY_PARTS["왼팔(팔꿈치·손목)"]),
        "오른팔 떨림(mm)": jitter_mm(seq, BODY_PARTS["오른팔(팔꿈치·손목)"]),
        "왼다리 떨림(mm)": jitter_mm(seq, BODY_PARTS["왼다리(무릎·발목·발끝)"]),
        "오른다리 떨림(mm)": jitter_mm(seq, BODY_PARTS["오른다리(무릎·발목·발끝)"]),
        "정강이 길이 변동(%)": length_variation(seq, SHIN_BONES),
        "팔 뼈 길이 변동(%)": length_variation(seq, ARM_BONES),
        "차는 발(오른발끝) 최고 높이(m)": seq[:, R_TOE, 1].max(),
    }


def clamp_ratio(seq):
    """높이 보정의 clamp(바닥 아래 → 0)로 값이 바뀐 관절 비율(%)"""
    foot = np.minimum(seq[:, L_TOE, 1], seq[:, R_TOE, 1])
    return 100 * np.mean(seq[:, :, 1] - foot[:, None] < -1e-6)


def load_reliability(name, n_frames):
    """
    p1 이 저장한 npz 에서
      vis      (T, 33): 관절별 visibility (MediaPipe 가 '보인다'고 판단한 정도, 0~1)
      offscreen(T, 33): 화면 밖 관절 (2D 위치가 0~1 밖). npz 에 image 가 없으면 None
    """
    paths = glob.glob(os.path.join(RAW_KEYPOINT_DIR, "**", f"{name}.npz"), recursive=True)
    if not paths:
        return None, None
    npz = np.load(paths[0], allow_pickle=True)
    vis = npz["data"][:, 5].astype(float).reshape(-1, 33)
    if len(vis) != n_frames:
        return None, None
    offscreen = None
    if "image" in npz.files and len(npz["image"]) == len(npz["data"]):
        xy = npz["image"].astype(float).reshape(-1, 33, 2)
        offscreen = ((xy < 0) | (xy > 1)).any(axis=2)
    return vis, offscreen


def load_frame_index(name, n_frames):
    """npz 의 frame 열 → 데이터 순서(0,1,2,...)마다 실제 영상 프레임 번호 (빠진 프레임 때문에 다를 수 있음)"""
    paths = glob.glob(os.path.join(RAW_KEYPOINT_DIR, "**", f"{name}.npz"), recursive=True)
    if paths:
        frames = np.unique(np.load(paths[0], allow_pickle=True)["data"][:, 0].astype(int))
        if len(frames) == n_frames:
            return frames
    return np.arange(n_frames)


# ------------------------------------------------------------
# 그래프
# ------------------------------------------------------------
def plot_heights(name, target, refined):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, sharey=True)
    for ax, seq, title in [(axes[0], target, "Height-corrected only (p1_2, provided method)"),
                           (axes[1], refined, "+ extra post-processing (p1_3)")]:
        ax.plot((seq[:, L_HIP, 1] + seq[:, R_HIP, 1]) / 2, color="black", label="Hip center")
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
    out = os.path.join(ANALYSIS_DIR, f"{name}_refined_height.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_bone_lengths(name, before, after):
    """오른쪽 정강이, 왼쪽/오른쪽 아래팔 길이가 프레임마다 어떻게 변하는지 (보정 전/후)"""
    bones = [((26, 28), "Right shin"), ((13, 15), "Left forearm (hidden)"), ((14, 16), "Right forearm")]
    fig, axes = plt.subplots(len(bones), 1, figsize=(10, 6), sharex=True)
    for ax, ((a, b), label) in zip(axes, bones):
        ax.plot(bone_length(before, a, b), color="tab:gray", label="before (height-corrected only)")
        ax.plot(bone_length(after, a, b), color="tab:red", label="after (p1_3)")
        ax.set_ylabel("m")
        ax.set_title(f"{label} length", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("Frame")
    fig.suptitle(f"{name}: bone length per frame")
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, f"{name}_bone_length.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


SKELETON = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (12, 14), (14, 16),
            (23, 25), (25, 27), (27, 29), (27, 31), (29, 31), (24, 26), (26, 28), (28, 30), (28, 32), (30, 32)]


def read_video_frame(name, t):
    """data/raw_videos/<이름>.mp4 에서 t 번째 프레임을 RGB 로 (없으면 None)"""
    paths = glob.glob(os.path.join(ROOT, "data", "raw_videos", f"{name}.*"))
    if not paths:
        return None
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(paths[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, t)
    ok, frame = cap.read()
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


def plot_frame(name, t, before, after, frame_index, experiments=()):
    """한 프레임을 [영상 | 교수님 보정 | 최종 | 실험들] 로 나란히 그린다 (옆에서 본 x-y)."""
    image = read_video_frame(name, int(frame_index[t]))
    panels = ([("Video", None)] if image is not None else []) + \
             [("Height-corrected only (p1_2)", before), ("After p1_3 (final)", after)] + list(experiments)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 4.6))
    for ax, (title, seq) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        if seq is None:
            ax.imshow(image)
            ax.axis("off")
            continue
        p = seq[t]
        for a, b in SKELETON:
            color = "tab:blue" if a in LEFT_LEG + [23] and b in LEFT_LEG else \
                    "tab:orange" if a in RIGHT_LEG + [24] and b in RIGHT_LEG else "gray"
            ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=color, linewidth=3)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_xlim(-0.9, 0.9)
        ax.set_ylim(-0.05, 1.9)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axes[-1].plot([], [], color="tab:blue", label="Left leg")
    axes[-1].plot([], [], color="tab:orange", label="Right leg")
    axes[-1].legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{name}: frame {int(frame_index[t])} ({frame_index[t] / FPS:.1f} s)")
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, f"{name}_frame_{int(frame_index[t])}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_sweep(name, sweep_df):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    w = sweep_df["창 크기"]
    axes[0].plot(w, sweep_df["전체 관절 떨림(mm)"], "o-", label="All joints")
    axes[0].plot(w, sweep_df["왼팔 떨림(mm)"], "s--", label="Left arm")
    axes[0].plot(w, sweep_df["오른다리 떨림(mm)"], "^--", label="Right leg")
    axes[0].set_title("Jitter (lower = smoother)")
    axes[0].set_ylabel("mm")
    axes[0].legend(fontsize=8)
    peak = sweep_df["차는 발(오른발끝) 최고 높이(m)"]
    kept = 100 * peak / peak.iloc[0]            # 스무딩 안 했을 때(창 1) 대비 몇 % 남았는지
    axes[1].plot(w, kept, "o-", color="tab:orange")
    for x, v in zip(w, kept):
        axes[1].annotate(f"{v:.1f}%", (x, v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    axes[1].set_ylim(80, 102)
    axes[1].set_title("Kicking toe peak kept (higher = better)")
    axes[1].set_ylabel("% of no smoothing")
    for ax in axes:
        ax.set_xlabel("Smoothing window (frames)")
        ax.set_xticks(list(w))
        ax.grid(alpha=0.3)
    fig.suptitle(f"{name}: smoothing window comparison")
    fig.tight_layout()
    out = os.path.join(ANALYSIS_DIR, f"{name}_smoothing.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def export_unity_csv(motion, path):
    """p1_2 의 export_unity_csv 와 같은 형식 (frame, landmark, x, y, z, visibility)"""
    T, J, _ = motion.shape
    xyz = motion.reshape(-1, 3)
    df = pd.DataFrame({"frame": np.repeat(np.arange(T), J), "landmark": np.tile(np.arange(J), T),
                       "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2], "visibility": 1.0})
    df.to_csv(path, index=False, encoding="utf-8")


# ------------------------------------------------------------
def main():
    raw_paths = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_raw.npy")))
    if not raw_paths:
        print("data/processed 에 _raw.npy 가 없습니다. p1_2_post_processing.py 를 먼저 실행하세요.")
        return
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    hc = create_height_corrected_target

    for path in raw_paths:
        name = os.path.basename(path)[: -len("_raw.npy")]
        raw = np.load(path)
        raw_vis, raw_off = load_reliability(name, len(raw))
        vis, off, seq = raw_vis, raw_off, raw
        if name.endswith("_L"):                      # 왼발 영상: 좌표와 visibility, 화면 밖 표시 모두 좌우 반전
            seq = mirror_left_right(raw)
            perm = lr_permutation()
            vis = None if vis is None else vis[:, perm]
            off = None if off is None else off[:, perm]
        unreliable = None
        if vis is not None:
            unreliable = vis < VIS_THRESHOLD
            if off is not None:
                unreliable = unreliable | off
        print(f"\n===== {name} ({len(raw)} frames) =====")
        if vis is None:
            print("※ npz 에서 visibility 를 읽지 못해 안 보이는 관절의 강한 스무딩과 채우기는 건너뜁니다.")
        elif off is None:
            print("※ npz 에 2D 화면 위치(image)가 없어 '화면 밖' 판단 없이 visibility 만 씁니다.")
            print("  → p1_create_raw_keypoints.py 새 버전으로 키포인트를 다시 뽑으면 화면 밖 다리도 찾습니다.")

        # ---- 문제 파악용: 부위별 visibility 와 떨림 (원본 영상 기준 왼쪽/오른쪽) ----
        rows = []
        for part, joints in BODY_PARTS.items():
            row = {"부위": part}
            if raw_vis is not None:
                row["visibility 평균(0~1)"] = raw_vis[:, joints].mean()
                row["visibility<0.5 비율(%)"] = 100 * np.mean(raw_vis[:, joints] < VIS_THRESHOLD)
            if raw_off is not None:
                row["화면 밖 비율(%)"] = 100 * np.mean(raw_off[:, joints])
            row["원본 떨림(mm)"] = jitter_mm(raw, joints)
            rows.append(row)
        body_df = pd.DataFrame(rows).round(3)
        body_df.to_csv(os.path.join(ANALYSIS_DIR, f"{name}_body_parts.csv"), index=False, encoding="utf-8-sig")
        print("[부위별 신뢰도와 떨림 (원본)]")
        print(body_df.to_string(index=False))

        # ---- 단계별 처리 ----
        s1, swapped = fix_leg_swaps(seq)
        s2, n_spikes = remove_spikes(s1)
        s3, low_joints = smooth_by_visibility(s2, vis)
        reliable = None if unreliable is None else ~unreliable
        lengths = reference_bone_lengths(s2, reliable)
        s4 = fix_bone_lengths(s3, lengths) if USE_BONE_FIX else s3
        # D. 믿을 수 없는 다리 채우기 (최종) + 비교 실험들
        def finish(x):   # 채운 뒤 나머지 처리(스무딩, 뼈 길이 고정)
            x = smooth_by_visibility(x, vis)[0]
            return fix_bone_lengths(x, lengths) if USE_BONE_FIX else x

        experiments = []          # (표/그림 이름, 결과)
        if vis is not None:
            low_vis = vis < VIS_THRESHOLD
            with_off = low_vis | off if off is not None else low_vis
            fill_mask = with_off if FILL_OFFSCREEN else low_vis
            f2, filled, counts = fill_unreliable(s2, fill_mask, method="donor", vis_ok=~low_vis)
            f4 = finish(f2)
            e2, _, _ = fill_unreliable(s2, fill_mask, method="linear")
            experiments.append(("(실험) ⑥ 대신 앞뒤 값 직선 잇기", "(exp) straight line", finish(e2)))
            p2, _, _ = fill_unreliable(s2, low_vis, method="donor", vis_ok=~low_vis, k=1, min_gap=0)
            experiments.append(("(실험) ⑥ 대신 가장 비슷한 1개 (가까운 프레임 포함)", "(exp) nearest 1 frame", finish(p2)))
        else:
            filled, counts, f4 = np.zeros((len(s2), 33), dtype=bool), {}, s4
        final = f4 if USE_FILL else s4

        print(f"\n다리 뒤바뀜으로 고친 프레임: {len(swapped)}개 {swapped[:20]}{' ...' if len(swapped) > 20 else ''}")
        print(f"튀는 값으로 고친 관절 수: {n_spikes}개 (전체 {seq.shape[0] * 33}개 중)")
        print(f"강하게({SMOOTH_WINDOW_LOW_VIS}프레임) 스무딩한 관절 번호: {low_joints}")
        print("기준 뼈 길이(m): " + ", ".join(
            f"{n} {lengths[l]:.3f}" for n, (l, _) in zip(["허벅지", "정강이", "뒤꿈치", "발끝", "위팔", "아래팔"], BONE_PAIRS)))
        print("[믿을 수 없는 다리 프레임]")
        for leg_name, leg in [("왼다리", LEFT_LEG), ("오른다리", RIGHT_LEG)]:
            if off is not None:
                print(f"   {leg_name} 화면 밖:          {frame_ranges(off[:, leg].any(axis=1))}")
            if vis is not None:
                print(f"   {leg_name} visibility 낮음:  {frame_ranges((vis[:, leg] < VIS_THRESHOLD).any(axis=1))}")
        if counts:
            print("믿을 수 없는 다리 채우기: " + ", ".join(f"{k} {v}개" for k, v in counts.items()))
            for leg_name, leg in [("왼다리", LEFT_LEG), ("오른다리", RIGHT_LEG)]:
                print(f"   {leg_name} 채운 프레임: {frame_ranges(filled[:, leg].any(axis=1))}")
            print(f"   → 최종 결과에 {'넣음' if USE_FILL else '안 넣음 (USE_FILL = False)'}")

        low_txt = f" / 안 보이는 관절 {SMOOTH_WINDOW_LOW_VIS}" if low_joints else ""
        stages = [
            ("① 원본 (MediaPipe)", seq, None),
            ("② 교수님 높이 보정 (p1_2)", hc(seq), seq),
            ("③ + 다리 뒤바뀜·튀는 값 보정", hc(s2), s2),
            (f"④ + 스무딩 (창 {SMOOTH_WINDOW}{low_txt})", hc(s3), s3),
        ]
        if USE_BONE_FIX:
            stages.append(("⑤ + 뼈 길이 고정", hc(s4), s4))
        if vis is not None:
            stages.append(("⑥ + 믿을 수 없는 다리 채우기" + (" (최종)" if USE_FILL else ""), hc(f4), f4))
            for label, _, x in experiments:
                stages.append((label, hc(x), x))
        rows = []
        for label, s, before_hc in stages:
            row = {"단계": label, **metrics(s)}
            row["clamp 된 관절 비율(%)"] = 0.0 if before_hc is None else clamp_ratio(before_hc)
            rows.append(row)
        stage_df = pd.DataFrame(rows).round(3)
        stage_df.to_csv(os.path.join(ANALYSIS_DIR, f"{name}_stages.csv"), index=False, encoding="utf-8-sig")
        print("\n[단계별 비교]  (① 원본은 골반이 원점이라 높이 관련 값은 의미 없음)")
        print(stage_df.T.to_string(header=False))

        # ---- 스무딩 창 크기 비교 실험 (③ 단계 데이터에 모든 관절 같은 창) ----
        rows = []
        for k in SWEEP_WINDOWS:
            rows.append({"창 크기": k, **metrics(hc(smooth(s2, k)))})
        sweep_df = pd.DataFrame(rows).round(3)
        sweep_df.to_csv(os.path.join(ANALYSIS_DIR, f"{name}_smoothing.csv"), index=False, encoding="utf-8-sig")
        print("\n[스무딩 창 크기 비교 (③ 데이터에 모든 관절 같은 창)]")
        print(sweep_df[["창 크기", "전체 관절 떨림(mm)", "왼팔 떨림(mm)", "오른다리 떨림(mm)",
                        "골반 떨림(mm)", "차는 발(오른발끝) 최고 높이(m)"]].to_string(index=False))

        # ---- 저장 ----
        refined = hc(final)
        np.save(os.path.join(PROCESSED_DIR, f"{name}_refined.npy"), refined)
        export_unity_csv(refined, os.path.join(PROCESSED_DIR, f"{name}_refined.csv"))
        print(f"\n저장: data/processed/{name}_refined.npy, {name}_refined.csv (Unity 용)")
        print(f"그래프: {plot_heights(name, stages[1][1], refined)}")
        print(f"그래프: {plot_bone_lengths(name, stages[1][1], refined)}")
        print(f"그래프: {plot_sweep(name, sweep_df)}")
        target = stages[1][1]
        frame_index = load_frame_index(name, len(raw))   # 데이터 순서 → 실제 영상 프레임 번호
        exp_panels = [(short, hc(x)) for _, short, x in experiments]
        legs = LEFT_LEG + RIGHT_LEG
        if FRAMES_TO_PLOT:
            plot_ts = [int(np.argmin(np.abs(frame_index - f))) for f in FRAMES_TO_PLOT]
        else:   # 다리 위치가 가장 많이 바뀐 프레임 (최종 보정, 실험마다 하나씩)
            plot_ts = [int(np.argmax(np.linalg.norm(refined[:, legs] - target[:, legs], axis=2).max(axis=1)))]
            for _, x in exp_panels:
                diff = np.linalg.norm(x[:, legs] - refined[:, legs], axis=2).max(axis=1)
                if diff.max() > 0.05:
                    plot_ts.append(int(np.argmax(diff)))
        for t in dict.fromkeys(plot_ts):
            print(f"그래프: {plot_frame(name, t, target, refined, frame_index, exp_panels)}")
        print(f"표: data/analysis/{name}_body_parts.csv, {name}_stages.csv, {name}_smoothing.csv")


if __name__ == "__main__":
    main()
