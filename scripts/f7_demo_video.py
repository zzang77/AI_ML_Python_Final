# -*- coding: utf-8 -*-
"""
[기말 7단계] 데모 영상 만들기  (▶ Run, 약 3분)
  학습에 쓰지 않은 테스트 영상 위에 예측한 동작, 확신도, 시간에 따른 예측을 표시한다.
  원본 영상(data/raw_videos)이 있어야 실행된다. 저작권 때문에 GitHub 에는 영상을 올리지 않았으므로,
  저장소만 받은 경우에는 p4_predict.py 로 같은 예측을 3D 화면에서 볼 수 있다.
  직접 찍은 영상이 있으면(f8_predict_my_video.py 를 먼저 실행) 그 영상을 먼저 보여 준다.
  [평가 이후 변경] 학습 영상 26개로 학습한 모델(final26)과 새 테스트 영상을 사용하고, 오른쪽의 점과 선 골격을
  유니티 사람 모델로 바꿨다 (f12_unity_export.py 가 만든 data/unity_frames 가 있을 때. 없으면 점과 선으로 그린다).
결과: data/output/demo.mp4
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import f3_experiments as f
import f10_more_experiments as f10
import p4_predict as p4

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "output" / "demo.mp4"
MY_DIR = ROOT / "data" / "my_videos"
UNITY = ROOT / "data" / "unity_frames"       # f12_unity_export.py 가 만든 유니티 그림
MODEL_NOTE = {"baseline": "베이스라인 모델", "final": "평가 때의 모델 (학습 영상 12개)", "final26": "최종 모델 (학습 영상 26개)"}
VIDEO_EXT = (".mp4", ".mov", ".avi", ".m4v")
USE_MY_VIDEOS = True       # 직접 찍은 영상이 있으면 그 영상으로 데모를 만든다. False 면 유튜브 테스트 영상만 사용
MAX_EACH = 20.0            # 직접 찍은 영상 하나를 보여 주는 최대 길이(초)
W, H, FPS = 1280, 720, 30
KO = {"deadlift": "데드리프트", "lunge": "런지", "squat_clean": "스쿼트 클린"}
EN = {"deadlift": "Deadlift", "lunge": "Lunge", "squat_clean": "Squat Clean"}
COLOR = {"deadlift": (74, 163, 232), "lunge": (255, 154, 61), "squat_clean": (61, 203, 154)}
BG, PANEL, INK, SUB, LINE, RED, OK = (15, 21, 28), (25, 33, 43), (240, 244, 248), (148, 163, 178), (52, 64, 78), (255, 92, 92), (120, 220, 130)
BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
         (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]

# 장면 순서: (종류, 내용). 모두 학습에 쓰지 않은 테스트 영상이다
SCENES = [
    ("card", "운동 동작 분류", ["데드리프트  ·  런지  ·  스쿼트 클린", "학습에 쓰지 않은 영상"], 3.5),
    ("play", dict(clips=["squat_clean_08"], model="final26", end=10.6)),
    ("play", dict(clips=["squat_clean_12"], model="final26", end=7.5)),
    ("play", dict(clips=["lunge_06"], model="final26", end=8.0)),
    ("play", dict(clips=["lunge_12a", "lunge_12b", "lunge_12c"], model="final26")),
    ("play", dict(clips=["deadlift_08"], model="final26", end=8.0)),
    ("play", dict(clips=["deadlift_10"], model="final26")),
    ("card", "틀린 장면 다시 보기", ["손을 가슴 앞에 모은 런지, 동작 사이에 쉬는 구간", "0.5배속"], 2.5),
    ("play", dict(clips=["lunge_08a"], model="final26", speed=0.5)),
    ("play", dict(clips=["deadlift_10"], model="final26", start=4.5, end=8.5, speed=0.5)),
    ("card", "같은 영상, 학습 영상이 12개일 때의 모델", ["런지를 데드리프트와 스쿼트 클린으로 예측한다"], 2.5),
    ("play", dict(clips=["lunge_08b"], model="final")),
    ("play", dict(clips=["lunge_08b"], model="final26")),
]
OLD_SCENES = [        # 직접 찍은 영상이 짧을 때 이어 붙이는 유튜브 테스트 영상
    ("play", dict(clips=["squat_clean_08"], model="final26", end=10.6)),
    ("play", dict(clips=["lunge_06"], model="final26", end=8.0)),
    ("play", dict(clips=["deadlift_08"], model="final26", end=8.0)),
]


def font(size, bold=True):
    for p in ([r"C:\Windows\Fonts\malgunbd.ttf"] if bold else [r"C:\Windows\Fonts\malgun.ttf"]) + ["/System/Library/Fonts/AppleSDGothicNeo.ttc"]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = {k: font(*v) for k, v in dict(huge=(54,), big=(46,), mid=(26,), body=(22, False), num=(24,), small=(18, False), tag=(24,)).items()}


class Writer:
    """ffmpeg 이 있으면 H.264 로, 없으면 OpenCV 로 저장"""
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.n, self.pipe, self.cv = 0, None, None
        if shutil.which("ffmpeg"):
            self.pipe = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                                          "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    def add(self, img):
        self.n += 1
        a = np.asarray(img)
        self.pipe.stdin.write(a.tobytes()) if self.pipe else self.cv.write(a[..., ::-1])

    def close(self):
        if self.pipe:
            self.pipe.stdin.close(); self.pipe.wait()
        else:
            self.cv.release()


def read_video(name):
    """영상의 프레임들과 fps"""
    cap, frames = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{name}.mp4")), []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    while True:
        ok, im = cap.read()
        if not ok:
            break
        if im.shape[0] > H:        # 화면 높이(720)보다 큰 영상은 줄여서 기억 (휴대폰 영상을 통째로 읽으면 메모리가 부족함)
            im = cv2.resize(im, (round(im.shape[1] * H / im.shape[0]), H), interpolation=cv2.INTER_AREA)
        frames.append(im[..., ::-1])
    cap.release()
    if not frames:
        raise FileNotFoundError(f"data/raw_videos/{name}.mp4 가 없습니다. 영상 없이 보려면 p4_predict.py 를 실행하세요.")
    return frames, fps


def load_scene(name, model_kind):
    """한 구간의 화면 정보: 영상 프레임, 2D 골격, 좌표, 프레임별 확률"""
    model, cfg, classes = p4.load_model(ROOT / "checkpoints" / f"{model_kind}_mlp.pth")
    motion = p4.load_motion(name, cfg["version"])
    prob = predict(model, cfg, motion, model_kind)
    z = np.load(ROOT / "data" / "raw_keypoints" / f"{name}.npz", allow_pickle=True)
    xy = z["image"].astype(float).reshape(-1, 33, 2)
    number = z["data"][:, 0].astype(float).reshape(-1, 33)[:, 0].astype(int)       # 좌표가 있는 프레임의 실제 번호
    video, fps = read_video(name)
    step = fps / 30 if fps < 29 else 1.0          # 24fps 영상은 좌표만 30fps 로 맞췄으므로(f1.to_30fps), 같은 시각의 영상 프레임을 찾는다
    raw, fixed = p4.load_motion(name, "raw"), cfg["feature"] == "align"
    pose = f.rotate_y(f.to_feature(raw, "align").reshape(-1, 33, 3), np.deg2rad(60)) if fixed else raw
    avatar = sorted((UNITY / ("front" if fixed else "original") / name).glob("*.jpg"))     # 유니티 그림 (프레임마다 한 장)
    return [dict(img=video[min(int(round(k * step)), len(video) - 1)], xy=xy[i], pose=pose[i], fixed=fixed, prob=prob[p4.clip_of_frame(i, len(prob), cfg["seq"])],
                 avatar=avatar[i] if i < len(avatar) else None)
            for i, k in enumerate(number)], classes


def predict(model, cfg, motion, model_kind):
    """조각마다의 확률. 최종 모델(final26)은 앞뒤 2개 조각과 평균한다 (실험 9)"""
    prob = p4.predict_clips(model, cfg, motion)
    return f10.average_neighbors(prob) if model_kind == "final26" else prob


def text(d, xy, s, fnt, fill=INK, anchor="la"):
    d.text(xy, s, font=F[fnt], fill=fill, anchor=anchor)


def skeleton(d, pts, color, width, joint):
    for a, b in BONES:
        d.line([tuple(pts[a]), tuple(pts[b])], fill=color, width=width)
    for j in range(11, 33):
        if not 17 <= j <= 22:
            x, y = pts[j]
            d.ellipse([x - joint, y - joint, x + joint, y + joint], fill=(255, 255, 255))


def draw(frame, answer, classes, strip, pos, note):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    p = frame["prob"]
    pred = classes[int(p.argmax())]
    wrong = answer in classes and pred != answer

    # 왼쪽: 원본 영상 + 2D 골격 + 예측 라벨
    h, w = frame["img"].shape[:2]
    s = min(H / h, 560 / w)
    vw, vh = int(w * s), int(h * s)
    x0, y0 = (560 - vw) // 2 if vw > 410 else 30, (H - vh) // 2
    img.paste(Image.fromarray(cv2.resize(frame["img"], (vw, vh), interpolation=cv2.INTER_AREA)), (x0, y0))
    skeleton(d, frame["xy"] * [vw, vh] + [x0, y0], COLOR[pred], 5, 4)
    if wrong:
        d.rectangle([x0, y0, x0 + vw - 1, y0 + vh - 1], outline=RED, width=8)
    label = f"{KO[pred]}  {p.max():.0%}"
    tw = d.textlength(label, font=F["mid"])
    ly = y0 + vh - 64
    d.rounded_rectangle([x0 + 16, ly, x0 + 44 + tw, ly + 46], 8, fill=COLOR[pred])
    text(d, (x0 + 30, ly + 23), label, "mid", BG, "lm")

    # 오른쪽: 정답, 예측, 확률
    X = max(x0 + vw + 45, 480)
    if note:
        text(d, (1240, 40), note, "small", SUB, "ra")
    if answer in classes:
        text(d, (X, 40), f"실제 동작   {KO[answer]}", "body", SUB)
    text(d, (X, 84), KO[pred], "big", COLOR[pred])
    if answer in classes:
        bx = X + d.textlength(KO[pred], font=F["big"]) + 24
        tag, c = ("× 오답", RED) if wrong else ("○ 정답", OK)
        d.rounded_rectangle([bx, 96, bx + 104, 138], 8, outline=c, width=3)
        text(d, (bx + 52, 116), tag, "tag", c, "mm")
    text(d, (X, 146), EN[pred], "body", SUB)
    for i, c in enumerate(classes):
        y = 214 + i * 74
        text(d, (X, y), KO[c], "body", INK if c == pred else SUB)
        text(d, (900, y), f"{p[i]:.0%}", "num", INK if c == pred else SUB, "ra")
        d.rounded_rectangle([X, y + 34, 900, y + 50], 5, fill=LINE)
        if p[i] > .012:
            d.rounded_rectangle([X, y + 34, X + (900 - X) * float(p[i]), y + 50], 5, fill=COLOR[c])

    # 모델에 넣는 관절 좌표 (최종 모델은 방향을 맞춘 뒤, 베이스라인은 원본 방향 그대로)
    # 유니티 그림이 있으면 사람 모델로, 없으면 점과 선으로 그린다. 점과 선만으로는 몸의 앞뒤가 헷갈리기 때문이다
    d.rounded_rectangle([940, 200, 1240, 560], 12, fill=PANEL)
    if frame.get("avatar"):
        a = Image.open(frame["avatar"]).convert("RGB")
        w, h = a.size
        a = a.crop((int(.16 * w), int(.10 * h), int(.84 * w), int(.96 * h))).resize((292, 316), Image.LANCZOS)
        mask = Image.new("L", a.size, 0)
        ImageDraw.Draw(mask).rounded_rectangle([0, 0, a.size[0] - 1, a.size[1] - 1], 9, fill=255)
        img.paste(a, (944, 204), mask)
        text(d, (1090, 540), "모델이 보는 자세 (방향을 맞춘 뒤)" if frame["fixed"] else "모델이 보는 자세 (찍힌 방향 그대로)", "small", SUB, "mm")
    else:
        q = frame["pose"]
        skeleton(d, np.stack([1090 + q[:, 0] * 180, 350 - q[:, 1] * 180], 1), COLOR[pred], 5, 4)
        text(d, (1090, 538), "방향을 맞춘 관절 좌표" if frame["fixed"] else "원본 관절 좌표", "small", SUB, "mm")

    # 아래: 시간에 따른 예측
    L, R, y = X, 1240, 628
    text(d, (L, y - 34), "시간에 따른 예측", "small", SUB)
    n = len(strip)
    for a, b, c, bad in strip.runs:
        xa, xb = L + (R - L) * a / n, L + (R - L) * b / n
        d.rectangle([xa, y, xb - 2, y + 30], fill=COLOR[c])
        if bad:
            d.rectangle([xa, y + 36, xb - 2, y + 42], fill=RED)
            if xb - xa > 22:
                text(d, ((xa + xb) / 2, y + 58), "오답", "small", RED, "mm")
    xp = L + (R - L) * (pos + .5) / n
    d.rectangle([xp - 2, y - 8, xp + 2, y + 38], fill=INK)
    return img


class Strip(list):
    """프레임별 예측을 이어진 구간 (시작, 끝, 클래스, 틀림) 으로 묶음"""
    def __init__(self, frames, classes, answer):
        super().__init__(classes[int(x["prob"].argmax())] for x in frames)
        self.runs, a = [], 0
        for i in range(1, len(self) + 1):
            if i == len(self) or self[i] != self[a]:
                self.runs.append((a, i, self[a], answer in classes and self[a] != answer))
                a = i


def play(out, clips, model, start=0.0, end=None, speed=1.0, answer=None):
    frames = []
    for name in clips:
        part, classes = load_scene(name, model)
        frames += part
    answer = answer or f.source_of(clips[0]).rsplit("_", 1)[0]
    strip = Strip(frames, classes, answer)
    a, b = int(start * FPS), min(len(frames), int(end * FPS) if end else len(frames))
    note = " · ".join(x for x in [MODEL_NOTE[model], f"{speed}배속" if speed != 1 else ""] if x)
    last, img = None, None
    for t in np.arange(a, b, speed):
        if int(t) != last:
            last, img = int(t), draw(frames[int(t)], answer, classes, strip, int(t), note)
        out.add(img)


def card(out, title, lines, sec):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text(d, (W / 2, 300), title, "huge", INK, "mm")
    for i, s in enumerate(lines):
        text(d, (W / 2, 385 + i * 44), s, "mid" if i == 0 else "body", SUB if i else (200, 211, 222), "mm")
    for i, c in enumerate(COLOR.values()):
        d.rectangle([W / 2 - 90 + i * 62, 226, W / 2 - 34 + i * 62, 234], fill=c)
    for _ in range(int(sec * FPS)):
        out.add(img)


def my_names():
    """직접 찍은 영상의 이름: data/my_videos 의 영상과 이미 좌표를 뽑아 둔 것 (유튜브 영상의 이름은 제외)"""
    import f1_prepare_data as f1
    names = {p.stem for p in MY_DIR.iterdir() if p.suffix.lower() in VIDEO_EXT} if MY_DIR.exists() else set()
    names |= {p.stem for p in (ROOT / "data" / "raw_keypoints").glob("*.npz")}
    import f9_add_videos as f9
    return sorted(n for n in names if not n.startswith("full_") and n not in f1.CLIPS and n not in f9.NEW_CLIPS
                  and f1.source_of(n) not in f1.SOURCES and f1.source_of(n) not in f9.NEW_SOURCES and f1.class_of(n) in f.CLASSES)


def wrong_runs(name, model_kind="final26"):
    """화면에 표시되는 예측이 틀린 구간 [(시작 초, 끝 초, 예측)]"""
    model, cfg, classes = p4.load_model(ROOT / "checkpoints" / f"{model_kind}_mlp.pth")
    motion = p4.load_motion(name, cfg["version"])
    prob = predict(model, cfg, motion, model_kind)
    answer = f.source_of(name).rsplit("_", 1)[0]
    pred = [classes[int(prob[p4.clip_of_frame(i, len(prob), cfg["seq"])].argmax())] for i in range(len(motion))]
    runs, a = [], 0
    for i in range(1, len(pred) + 1):
        if i == len(pred) or pred[i] != pred[a]:
            if pred[a] != answer:
                runs.append((a / FPS, i / FPS, pred[a]))
            a = i
    return runs


def my_scenes():
    """직접 찍은 영상으로 만든 장면 순서. 영상이 없으면 None"""
    cls = lambda n: f.source_of(n).rsplit("_", 1)[0]
    names = [n for n in my_names() if (ROOT / "data" / "raw_videos" / f"{n}.mp4").exists()
             and (ROOT / "data" / "processed" / f"{n}_raw.npy").exists()]
    if not names:
        return None
    names.sort(key=lambda n: (["squat_clean", "lunge", "deadlift"].index(cls(n)), n))
    length = {n: len(p4.load_motion(n, "raw")) / FPS for n in names}
    runs = sorted(((b - a, n, a, b, c) for n in names for a, b, c in wrong_runs(n) if b - a >= 0.4 and a < MAX_EACH), reverse=True)
    bad = []
    for r in runs:                                             # 영상마다 가장 긴 틀린 구간 하나씩, 두 영상까지
        if len(bad) < 2 and r[1] not in [x[1] for x in bad]:
            bad.append(r)
    replay = [(n, max(0.0, a - 0.5), min(b + 0.5, a + 2.5, length[n])) for _, n, a, b, c in bad]
    fixed = 3.5 + 2.5 + (sum(e - s for _, s, e in replay) / 0.35 if bad else 2.5 / 0.35)
    each = min(MAX_EACH, (175 - fixed) / len(names))          # 전체가 3분을 넘지 않게
    scenes = [("card", "운동 동작 분류", ["데드리프트  ·  런지  ·  스쿼트 클린", "학습에 쓰지 않은 영상  ·  직접 촬영"], 3.5)]
    scenes += [("play", dict(clips=[n], model="final26", end=min(length[n], each))) for n in names]
    total = fixed + sum(min(length[n], each) for n in names)
    if total < 62:                                             # 1분보다 짧으면 유튜브 테스트 영상도 이어서 보여 줌
        scenes += [("card", "다른 테스트 영상", ["유튜브 영상 3개"], 2.5)] + OLD_SCENES
    if bad:
        obj = {"deadlift": "데드리프트를", "lunge": "런지를", "squat_clean": "스쿼트 클린을"}
        to = {"deadlift": "데드리프트로", "lunge": "런지로", "squat_clean": "스쿼트 클린으로"}
        what = ", ".join(dict.fromkeys(f"{obj[cls(n)]} {to[c]}" for _, n, a, b, c in bad))
        scenes.append(("card", "틀린 장면 다시 보기", [f"{what} 예측한 순간", "0.35배속"], 2.5))
        scenes += [("play", dict(clips=[n], model="final26", start=s, end=e, speed=0.35)) for n, s, e in replay]
    else:                                                      # 직접 찍은 영상에서 틀린 장면이 없으면 유튜브 테스트 영상의 틀린 장면
        scenes += SCENES[7:10]
    return scenes


def main(out_path=None):
    scenes = (USE_MY_VIDEOS and my_scenes()) or SCENES
    out = Writer(Path(out_path) if out_path else OUT)
    for kind, *args in scenes:
        if kind == "card":
            card(out, *args)
        else:
            play(out, **args[0])
        print(f"{kind:5s} → {out.n / FPS:5.1f}초까지 완료")
    out.close()
    print(f"저장: {out_path or OUT}  ({out.n / FPS:.1f}초)")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
