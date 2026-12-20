"""
두 가지 모션을 Viser 에서 나란히 재생한다.
(교수님 utils/viser_test.py 의 PoseViser 를 바탕으로, 보기 편하게 바꾼 버전)

  [수정 1] 왼쪽 팔·다리 = 파란색, 오른쪽 팔·다리 = 빨간색, 몸통 = 회색
           → 교수님 뷰어는 양쪽 다리가 같은 색이라, 옆에서 보면 어느 다리로 차는지 헷갈린다
  [수정 2] 화면 오른쪽 패널: [재생] 체크박스, [프레임] 슬라이더
           → 멈춘 뒤 슬라이더로 원하는 프레임을 골라 볼 수 있다 (보고서 캡처용)
  [수정 3] 각 골격 머리 위에 이름(target / refined 등) 표시, 위쪽 방향을 y 로 맞춤
  [수정 4] 처음 화면을 '영상과 같은 옆 방향'에서 멀리 보도록 맞춤 (원근 때문에 두 골격이 달라 보이는 것 줄이기)
           화면을 돌린 뒤 패널의 [영상 방향으로 보기] 버튼을 누르면 다시 돌아옴

  raw     : MediaPipe 원본
  target  : 교수님 높이 보정 후 (p1_2)
  refined : 추가 보정 후 (p1_3)

실행 (final_project 폴더에서):
    python view_motion.py                              -> 아래 설정(NAME, FIRST, SECOND)대로
    python view_motion.py sidekick_01                  -> sidekick_01 을 설정대로
    python view_motion.py sidekick_01 raw target       -> 원본 vs 교수님 보정
VS Code 의 ▶ 실행 버튼은 뒤에 이름을 붙일 수 없으므로, 아래 설정 값을 바꿔서 실행하면 된다.
브라우저에서 http://localhost:8080 을 연다. 멈출 때는 터미널에서 Ctrl + C.
"""
import glob
import os
import sys
import time

import numpy as np
import viser

ROOT = os.path.dirname(os.path.abspath(__file__))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FPS = 30          # 영상의 fps와 맞추면 실제 속도로 재생된다
OFFSET = 1.5      # 두 골격 사이 간격 (m)

# ---------------- 설정 (▶ 실행 버튼으로 돌릴 때 여기만 바꾸기) ----------------
NAME = None          # 볼 영상 이름. None 이면 data/processed 의 첫 번째 영상 (예: "sidekick_01")
FIRST = None         # 왼쪽 골격. None 이면 refined 가 있을 때 "target", 없으면 "raw"
SECOND = None        # 오른쪽 골격. None 이면 refined 가 있을 때 "refined", 없으면 "target"
# -------------------------------------------------------------------------------

# 뼈 연결 (교수님 POSE_CONNECTIONS 와 같은 뼈를 몸통 / 왼쪽 / 오른쪽으로 나눔)
TORSO = [(11, 12), (11, 23), (12, 24), (23, 24)]
LEFT = [(11, 13), (13, 15), (23, 25), (25, 27), (27, 29), (29, 31), (27, 31)]
RIGHT = [(12, 14), (14, 16), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32)]
SEGMENTS = TORSO + LEFT + RIGHT
GRAY, BLUE, RED = (0.55, 0.55, 0.55), (0.15, 0.45, 1.0), (1.0, 0.25, 0.2)
SEG_COLORS = np.array([[c, c] for c in [GRAY] * len(TORSO) + [BLUE] * len(LEFT) + [RED] * len(RIGHT)])
LEFT_JOINTS = [1, 2, 3, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
RIGHT_JOINTS = [4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]
POINT_COLORS = np.array([BLUE if j in LEFT_JOINTS else RED if j in RIGHT_JOINTS else GRAY for j in range(33)])


def load_sequences():
    """명령줄에 쓴 값 > 위 설정 > 기본값 순서로 이름과 비교할 두 가지를 정하고 불러온다."""
    name = sys.argv[1] if len(sys.argv) > 1 else NAME
    if name is None:
        targets = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_target.npy")))
        if not targets:
            sys.exit("data/processed 에 _target.npy 가 없습니다. p1_2_post_processing.py 를 먼저 실행하세요.")
        name = os.path.basename(targets[0])[: -len("_target.npy")]
    has_refined = os.path.exists(os.path.join(PROCESSED_DIR, f"{name}_refined.npy"))
    first = sys.argv[2] if len(sys.argv) > 2 else (FIRST or ("target" if has_refined else "raw"))
    second = sys.argv[3] if len(sys.argv) > 3 else (SECOND or ("refined" if has_refined else "target"))
    seqs = {}
    for kind in (first, second):
        path = os.path.join(PROCESSED_DIR, f"{name}_{kind}.npy")
        if not os.path.exists(path):
            sys.exit(f"{path} 가 없습니다. (raw/target 은 p1_2, refined 는 p1_3 를 먼저 실행)")
        seqs[kind] = np.load(path)
    return name, first, second, seqs[first], seqs[second]


def add_ground_grid(server, size=2.0, spacing=0.2):
    """교수님 뷰어와 같은 바닥 격자 (y = 0)"""
    x = np.arange(-size, size + OFFSET + spacing, spacing)
    z = np.arange(-size, size + spacing, spacing)
    vertical = np.array([[[xi, 0, -size], [xi, 0, size]] for xi in x])
    horizontal = np.array([[[-size, 0, zi], [size + OFFSET, 0, zi]] for zi in z])
    grid = np.concatenate([vertical, horizontal], axis=0)
    server.scene.add_line_segments("/ground_grid", points=grid,
                                   colors=np.full((len(grid), 2, 3), 0.85), line_width=1.5)


class Skeleton:
    """골격 하나 (점 + 색깔 있는 뼈 + 이름표)"""

    def __init__(self, server, tag, label, shift):
        self.shift = np.array([shift, 0.0, 0.0])
        self.points = server.scene.add_point_cloud(f"/{tag}/points", points=np.zeros((33, 3)),
                                                   colors=POINT_COLORS, point_size=0.03)
        self.lines = server.scene.add_line_segments(f"/{tag}/bones", points=np.zeros((len(SEGMENTS), 2, 3)),
                                                    colors=SEG_COLORS, line_width=4.0)
        try:
            self.label = server.scene.add_label(f"/{tag}/label", text=label, position=(shift, 2.0, 0.0))
        except Exception:      # 오래된 viser 버전이면 이름표 없이
            self.label = None

    def update(self, pts):
        p = pts + self.shift
        self.points.points = p
        self.lines.points = np.array([[p[a], p[b]] for a, b in SEGMENTS])
        if self.label is not None:
            self.label.position = (self.shift[0], float(p[:, 1].max()) + 0.25, float(p[:, 2].mean()))


def set_side_view(client):
    """영상과 같은 방향(사람 옆모습, 차는 쪽이 오른쪽)에서, 멀리서 좁은 화각으로 본다 (원근 왜곡 줄이기)"""
    try:
        client.camera.up_direction = (0.0, 1.0, 0.0)
        client.camera.fov = 0.35                                   # 약 20도 (좁을수록 원근 차이가 작음)
        client.camera.position = (OFFSET / 2, 1.0, 9.0)
        client.camera.look_at = (OFFSET / 2, 0.8, 0.0)
    except Exception:
        pass


def main():
    name, first, second, seq1, seq2 = load_sequences()
    T = min(len(seq1), len(seq2))
    print(f"{name}: 왼쪽 = {first} {seq1.shape}, 오른쪽 = {second} {seq2.shape}")
    print("왼쪽 팔·다리 = 파란색, 오른쪽 팔·다리 = 빨간색")
    print("브라우저에서 http://localhost:8080 접속 → 오른쪽 패널에서 [재생] 끄고 [프레임] 슬라이더로 원하는 장면 보기")
    print("끝내려면 이 터미널에서 Ctrl+C")

    server = viser.ViserServer()
    try:
        server.scene.set_up_direction("+y")     # 위쪽 = y (바닥 격자가 x-z 평면)
    except Exception:
        pass
    add_ground_grid(server)
    server.on_client_connect(set_side_view)                         # 브라우저가 연결되면 옆 방향으로
    sk1 = Skeleton(server, "first", first, 0.0)
    sk2 = Skeleton(server, "second", second, OFFSET)

    # 재생 / 프레임 조절 패널
    try:
        play = server.gui.add_checkbox("재생 (Play)", initial_value=True)
        slider = server.gui.add_slider("프레임 (Frame)", min=0, max=T - 1, step=1, initial_value=0)
        info = server.gui.add_markdown("")
        side_button = server.gui.add_button("영상 방향으로 보기")

        @side_button.on_click
        def _(event):
            set_side_view(event.client)
    except Exception:        # 오래된 viser 버전이면 패널 없이 계속 재생
        play = slider = info = None

    t = 0
    try:
        while True:
            if play is None or play.value:
                t = (t + 1) % T
                if slider is not None:
                    slider.value = t
            else:
                t = int(slider.value)
            sk1.update(seq1[t])
            sk2.update(seq2[t])
            if info is not None:
                info.content = f"**{t} / {T - 1}** 프레임 ({t / FPS:.1f} 초)"
            time.sleep(1 / FPS)
    except KeyboardInterrupt:
        print("🛑 Stopped.")
        server.stop()


if __name__ == "__main__":
    main()
