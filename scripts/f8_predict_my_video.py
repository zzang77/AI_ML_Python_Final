# -*- coding: utf-8 -*-
"""
[기말 8단계] 서술형 평가 이후 추가: 직접 찍은 테스트 영상 평가  (▶ Run)

  1) data/my_videos 폴더에 영상을 넣는다. 파일 이름은 '클래스_번호'
       예) deadlift_21.mp4, lunge_21.mov, squat_clean_21.mp4     (01~15 는 유튜브 영상의 번호이므로 21 부터)
  2) 앞뒤에 걸어오는 장면이 있으면 아래 CUT 에 동작 구간(초)을 적는다.
  3) 실행하면
       - 영상에서 관절 좌표를 뽑아 data/raw_keypoints/<이름>.npz 로 저장한다 (한 번 뽑은 영상은 다시 뽑지 않음).
       - 세 모델을 시드 0·1·2 로 학습해서 직접 찍은 영상을 예측한다.
           베이스라인      학습 영상 12개 (f4_final_test.py 와 같음)
           평가 때 최종    최종 설정 + 학습 영상 12개 (f4_final_test.py 와 같음. 서술형 평가 때의 최종 모델)
           최종            최종 설정 + 학습 영상 26개 + 앞뒤 2개 조각과 평균 (f10_more_experiments.py 와 같음)
         학습 데이터와 설정이 그대로이므로 모델은 바뀌지 않고, 직접 찍은 영상은 학습에 들어가지 않는다.
       - 틀린 원인을 확인한다 (최종 모델은 바꾸지 않는다. 테스트 결과로 모델을 고르면 안 되기 때문이다).
           속도           좌표를 1.5배, 2배, 3배 빠르게 바꿔서 같은 모델로 예측
           동작 크기      관절 속도, 무릎 각도, 손목 높이, 골반 너비를 학습 영상과 비교
           가까운 영상    직접 찍은 조각마다 가장 가까운 학습 조각이 어느 영상의 것인지 (정면 맞춤 뒤 좌표의 거리)
           빼고 학습      가장 가까웠던 학습 영상(REMOVE)을 하나씩 빼고 다시 학습해서 예측이 바뀌는지
       - 예측을 표시한 영상을 data/output/my_<이름>.mp4 로 저장한다.
     휴대폰의 mov, 60fps, 세로 영상, 4K 영상도 그대로 넣으면 된다.

  영상이 없어도 data/raw_keypoints 에 좌표(npz)가 있으면 같은 표가 나온다 (GitHub 에는 영상 대신 좌표만 올림).

결과: results/my_test.csv (모델·시드별), results/my_videos.csv (영상별), results/my_test_clips.csv (조각별),
      results/my_by_view.csv (찍은 방향별 예측), results/my_speed.csv (속도를 바꿨을 때), results/my_measure.csv (동작 크기 비교),
      results/my_nearest.csv (가장 가까운 학습 영상), results/my_remove.csv (학습 영상을 하나 뺐을 때),
      results/figures/my_test.png, results/figures/my_cause.png
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import f1_prepare_data as f1
import f3_experiments as f
import f7_demo_video as f7
import f10_more_experiments as f10
import p4_predict as p4

ROOT = Path(__file__).resolve().parent.parent
MY_DIR = f7.MY_DIR
OUT = ROOT / "results"
MAX_SIDE = 1280            # 이보다 큰 영상은 긴 쪽을 이 크기로 줄여서 좌표를 뽑는다
SAVE_VIDEO = True          # 예측을 표시한 영상(data/output/my_<이름>.mp4)을 저장할지
# 모델 이름: (베이스라인에서 바꾼 설정, 학습에 쓰는 유튜브 영상 수, 앞뒤로 평균하는 조각 수)
MODELS = {"베이스라인": ({}, 12, 0), "평가 때 최종": (f.FINAL, 12, 0), "최종": (f.FINAL, 26, f10.FINAL_NEIGHBORS)}
SPEEDS = [1, 1.5, 2, 3]    # 원인 확인: 좌표를 이 배수만큼 빠르게 바꿔서 최종 모델로 예측
# 원인 확인: 틀린 영상의 조각과 가장 가까웠던 학습 영상 (my_nearest.csv 에서 확인). 하나씩 빼고 최종 모델을 다시 학습해 본다
REMOVE = ["squat_clean_11", "deadlift_11"]
CUT = {
    # "이름": (시작 초, 끝 초). 자리에 선 때부터 마지막 반복이 끝날 때까지만 쓴다 (걸어 들어오고 나가는 장면 제외).
    # 아래 값은 예측을 돌리기 전에 영상 화면만 보고 정했다.
    "squat_clean_21": (3.0, 30.5),
    "deadlift_21": (3.5, 29.5),
    "lunge_21": (3.0, 19.0),
    "squat_clean_22": (2.0, 29.8),
    "deadlift_22": (2.5, 23.5),
    "lunge_22": (3.0, 19.0),
}
VIEW = {"squat_clean_21": "대각선 앞", "deadlift_21": "대각선 앞", "lunge_21": "대각선 앞",       # 카메라가 사람을 본 방향
        "squat_clean_22": "옆", "deadlift_22": "옆", "lunge_22": "옆"}
MEASURES = ["관절 속도(m/s)", "가장 굽힌 무릎 각도(도)", "손목 최고 높이(어깨 기준, m)", "골반 너비 추정(m)", "어깨 너비 추정(m)"]


def source_path(name):
    """data/my_videos 안의 원본 영상. 없으면 None"""
    if MY_DIR.exists():
        for p in sorted(MY_DIR.iterdir()):
            if p.stem == name and p.suffix.lower() in f7.VIDEO_EXT:
                return p
    return None


def extract(name):
    """영상 → 30fps 로 자르기 → 3D 좌표 (f1_prepare_data 와 같은 방법). 반환: 후처리 없는 좌표, 후처리한 좌표, 못 믿는 다리 비율(%)"""
    path = source_path(name)
    video, npz = f1.VIDEO_DIR / f"{name}.mp4", f1.NPZ_DIR / f"{name}.npz"
    stamp = f1.PROCESSED_DIR / f"{name}_my.json"
    if path is not None:
        key = {"size": path.stat().st_size, "mtime": int(path.stat().st_mtime), "cut": list(CUT.get(name, (0, None))), "max_side": MAX_SIDE}
        if not (video.exists() and npz.exists() and stamp.exists() and json.loads(stamp.read_text()) == key):
            p1 = importlib.import_module("p1_create_raw_keypoints")
            start, end = CUT.get(name, (0, None))
            p1.trim_video(str(path), str(video), start, end, max_side=MAX_SIDE)
            p1.pose_model = p1.mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True, enable_segmentation=False,
                                            min_detection_confidence=0.5, min_tracking_confidence=0.5)
            p1.extract_3d_keypoints(str(video), str(f1.NPZ_DIR), name)
            f1.to_30fps(video, npz)
            stamp.write_text(json.dumps(key))
    p12 = importlib.import_module("p1_2_post_processing")
    p13 = importlib.import_module("p1_3_extra_post_processing")
    raw = p12.load_raw_keypoints(str(npz))
    # 데모(f7), 유니티(f12), p4 가 읽는 파일. 이름이 *_refined.npy 가 아니므로 학습 목록(f3.list_names)에는 들어가지 않는다.
    np.save(f1.PROCESSED_DIR / f"{name}_raw.npy", raw)
    np.save(f1.PROCESSED_DIR / f"{name}_target.npy", p12.create_height_corrected_target(raw))     # 발이 바닥에 닿게 높이만 옮긴 좌표 (그리기용)
    refined, info = f1.refine(raw, name, p13)          # 베이스라인 입력용. 파일로 저장하지 않는다
    return raw, refined, info["믿을 수 없는 다리 값(%)"]


def faster(m, k):
    """좌표 (T,33,3) 를 k배 빠르게: k프레임마다 한 장을 뽑는다 (사이 값은 앞뒤 프레임을 이어서 계산)"""
    if k == 1:
        return m
    t = np.arange(0, len(m) - 1, k)
    i = np.floor(t).astype(int)
    a = (t - i)[:, None, None]
    return m[i] * (1 - a) + m[i + 1] * a


def evaluate(motions):
    """모델마다 f4, f10 과 같은 학습(시드 3개) → 직접 찍은 영상의 조각마다 예측. 최종 모델은 속도를 바꾼 좌표도 예측한다"""
    rows, fast = [], []
    for label, (chg, n_train, k) in MODELS.items():
        train = f10.clip_names(f10.TRAIN_SETS[n_train])
        assert not set(f.source_of(n) for n in train) & set(motions), "직접 찍은 영상이 학습 목록에 들어 있습니다"
        cfg = {**f.BASE, **chg}
        feats, meta = [], []
        for speed in (SPEEDS if label == "최종" else [1]):
            for name, m in motions.items():
                motion = faster(m[cfg["version"]], speed)
                for i, s in enumerate(range(0, len(motion) - cfg["seq"] + 1, 15)):
                    feats.append(f.to_feature(motion[s:s + cfg["seq"]], cfg["feature"]))
                    meta.append((speed, name, i))
        X = np.asarray(feats, np.float32)
        meta = pd.DataFrame(meta, columns=["속도", "영상", "조각"])
        for seed in f.SEEDS:
            Xtr, ytr, _ = f.make_set(train, cfg, True, np.random.default_rng(seed))
            prob, _, _ = f.train_predict(Xtr, ytr, X, cfg, seed)
            for (speed, name), g in meta.groupby(["속도", "영상"], sort=False):
                p = prob[g.index.to_numpy()]
                alone = [f.CLASSES[int(i)] for i in p.argmax(1)]            # 조각 하나만 보고 낸 답
                if k:                                                       # 앞뒤 k개 조각과 평균 (실험 9)
                    p = f10.average_neighbors(p, k)
                pred = [f.CLASSES[int(i)] for i in p.argmax(1)]
                truth = f1.class_of(name)
                if speed == 1:
                    for i, q in enumerate(p):
                        rows.append(dict(모델=label, 시드=seed, 영상=name, 조각=i, 시작초=i * 0.5, 정답=truth, 예측=pred[i],
                                         **{"평균 전 예측": alone[i]}, **{c: float(v) for c, v in zip(f.CLASSES, q)}))
                if label == "최종":
                    fast.append({"속도(배)": speed, "시드": seed, "영상": name, "정답": truth, "조각 수": len(p),
                                 "맞힌 조각": int(sum(x == truth for x in pred)), "영상의 답": f.CLASSES[int(p.mean(0).argmax())],
                                 **{f"→{c}": int(sum(x == c for x in pred)) for c in f.CLASSES}})
    return pd.DataFrame(rows), pd.DataFrame(fast)


def same_as_saved(clips, motions):
    """시드 0 으로 다시 학습한 최종 모델이 저장된 모델(checkpoints/final26_mlp.pth)과 같은 예측을 하는지 확인"""
    model, cfg, _ = p4.load_model(ROOT / "checkpoints" / "final26_mlp.pth")
    s = clips[(clips["모델"] == "최종") & (clips["시드"] == 0)]
    diff = 0.0
    for name, m in motions.items():
        diff = max(diff, float(np.abs(f10.average_neighbors(p4.predict_clips(model, cfg, m["raw"])) - s[s["영상"] == name][f.CLASSES].to_numpy()).max()))
    return diff < 1e-4


def summarize(clips, info):
    """모델·시드별 표와 영상별 표"""
    clips = clips.assign(맞음=clips["정답"] == clips["예측"])
    rows = []
    for (label, seed), s in clips.groupby(["모델", "시드"], sort=False):
        v = s.groupby(["영상", "정답"])[f.CLASSES].mean()
        rows.append({"모델": label, "시드": seed, "조각 수": len(s), "조각 정확도": s["맞음"].mean(), "영상 수": len(v),
                     "맞힌 영상": int((v.idxmax(axis=1) == v.index.get_level_values(1)).sum())})
    by_model = pd.DataFrame(rows)
    rows = []
    for name, s in clips.groupby("영상"):
        row = {"영상": name, "정답": s["정답"].iloc[0], "찍은 방향": VIEW.get(name, ""), "길이(초)": info[name]["sec"],
               "믿을 수 없는 다리 값(%)": round(info[name]["hidden"], 1)}
        for label in MODELS:
            t = s[s["모델"] == label]
            answers = t.groupby("시드")[f.CLASSES].mean().idxmax(axis=1)
            row[f"{label} 조각 정확도"] = t["맞음"].mean()
            row[f"{label} 맞힌 조각(시드 3개 합계)"] = f"{int(t['맞음'].sum())}/{len(t)}"
            row[f"{label} 영상의 답(시드 0,1,2)"] = ", ".join(answers)
            row[f"{label} 맞힌 시드"] = f"{int((answers == row['정답']).sum())}/{len(answers)}"
        rows.append(row)
    return by_model, pd.DataFrame(rows)


def view_table(clips):
    """찍은 방향과 정답마다 최종 모델이 무엇으로 예측했는지 (시드 3개 합계)"""
    s = clips[clips["모델"] == "최종"]
    rows = []
    for (view, truth), t in s.assign(방향=s["영상"].map(lambda n: VIEW.get(n, ""))).groupby(["방향", "정답"], sort=False):
        rows.append({"찍은 방향": view, "정답": truth, "조각 수": len(t), "조각 정확도": float((t["예측"] == truth).mean()),
                     **{f"→{c}": int((t["예측"] == c).sum()) for c in f.CLASSES}})
    return pd.DataFrame(rows).sort_values(["찍은 방향", "정답"]).reset_index(drop=True)


def speed_table(fast):
    """속도를 바꿨을 때 영상별 조각 정확도 (시드 3개 합계)"""
    rows = []
    for speed, s in fast.groupby("속도(배)"):
        row = {"속도(배)": speed}
        for name, t in s.groupby("영상"):
            row[name] = t["맞힌 조각"].sum() / t["조각 수"].sum()
        row["전체 조각 정확도"] = s["맞힌 조각"].sum() / s["조각 수"].sum()
        row["맞힌 영상(시드 평균)"] = (s["영상의 답"] == s["정답"]).groupby(s["시드"]).sum().mean()
        rows.append(row)
    return pd.DataFrame(rows)


def measures_of(m):
    """좌표 (T,33,3) → 동작의 빠르기와 크기, 추정된 몸 크기"""
    up = np.sign(m[:, [11, 12], 1].mean() - m[:, [23, 24], 1].mean())             # 어깨가 골반보다 위에 있는 쪽을 + 로
    wrist = up * (m[:, [15, 16], 1].mean(1) - m[:, [11, 12], 1].mean(1))          # 손목이 어깨보다 얼마나 위에 있는가
    knee = f.joint_angles(m)[:, :2].mean(1) * 180                                 # 두 무릎 각도의 평균 (180 = 다 폄)
    hip = (m[:, 24] - m[:, 23]).mean(0)
    return {"관절 속도(m/s)": float(np.linalg.norm(np.diff(m, axis=0), axis=2).mean() * 30),
            "가장 굽힌 무릎 각도(도)": float(np.percentile(knee, 5)),
            "손목 최고 높이(어깨 기준, m)": float(np.percentile(wrist, 95)),
            "골반 너비 추정(m)": float(np.linalg.norm(m[:, 24] - m[:, 23], axis=1).mean()),
            "어깨 너비 추정(m)": float(np.linalg.norm(m[:, 12] - m[:, 11], axis=1).mean()),
            "정면 맞춤 회전(도)": float(np.degrees(np.arctan2(hip[2], hip[0])))}


def measure_table(motions):
    """직접 찍은 영상과 학습 영상 26개(구간별)의 동작 크기. 가운데에 학습 영상의 클래스 평균을 붙인다"""
    rows = [{"구분": "직접 찍은 영상", "이름": n, "클래스": f1.class_of(n), "찍은 방향": VIEW.get(n, ""), **measures_of(m["raw"])} for n, m in motions.items()]
    train = [{"구분": "학습 영상", "이름": n, "클래스": f1.class_of(n), "찍은 방향": "", **measures_of(p4.load_motion(n, "raw"))}
             for n in f10.clip_names(f10.TRAIN_SETS[26])]
    t = pd.DataFrame(train)
    mean = [{"구분": "학습 영상 평균", "이름": f"{c} 구간 {len(s)}개", "클래스": c, "찍은 방향": "", **s[MEASURES].mean().to_dict()}
            for c, s in t.groupby("클래스")]
    return pd.concat([pd.DataFrame(rows), pd.DataFrame(mean), t], ignore_index=True)


def my_clips(motions, cfg):
    """직접 찍은 영상의 조각 특징 (조각 수, seq, 특징 수)과 조각마다의 영상 이름"""
    feats, who = [], []
    for name, m in motions.items():
        motion = m[cfg["version"]]
        for s in range(0, len(motion) - cfg["seq"] + 1, 15):
            feats.append(f.to_feature(motion[s:s + cfg["seq"]], cfg["feature"]))
            who.append(name)
    return np.asarray(feats, np.float32), np.array(who)


def nearest_table(motions):
    """직접 찍은 조각마다, 모델에 들어가는 값(정면 맞춤 뒤의 좌표 5,940개)이 가장 가까운 학습 조각이 어느 영상의 것인지"""
    cfg = {**f.BASE, **f.FINAL}
    Xtr, _, meta = f.make_set(f10.clip_names(f10.TRAIN_SETS[26]), cfg, True, np.random.default_rng(0))
    Xtr = Xtr.reshape(len(Xtr), -1)
    src = np.repeat([m[0] for m in meta], len(Xtr) // len(meta))          # 학습 조각마다 (원본, 좌우 반전)이 들어 있다
    X, who = my_clips(motions, cfg)
    X = X.reshape(len(X), -1)
    d2 = (X ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * X @ Xtr.T
    near, dist = src[d2.argmin(1)], np.sqrt(np.maximum(d2.min(1), 0))
    rows = []
    for name in motions:
        s = pd.Series(near[who == name])
        cls = s.map(f1.class_of).value_counts()
        rows.append({"영상": name, "정답": f1.class_of(name), "찍은 방향": VIEW.get(name, ""), "조각 수": len(s),
                     **{f"가장 가까운 조각이 {c}": int(cls.get(c, 0)) for c in f.CLASSES},
                     "가장 가까운 학습 영상(조각 수)": ", ".join(f"{k} {v}" for k, v in s.value_counts().head(3).items()),
                     "가장 가까운 거리(평균)": float(dist[who == name].mean())})
    # 비교 기준: 학습 조각이 '다른' 학습 영상의 조각과 떨어진 가장 가까운 거리
    own = Xtr[::len(Xtr) // len(meta)]
    t2 = (own ** 2).sum(1)[:, None] + (Xtr ** 2).sum(1)[None, :] - 2 * own @ Xtr.T
    t2[np.array([m[0] for m in meta])[:, None] == src[None, :]] = np.inf
    rows.append({"영상": "참고: 학습 조각에서 다른 학습 영상까지", "조각 수": len(own), "가장 가까운 거리(평균)": float(np.sqrt(np.maximum(t2.min(1), 0)).mean())})
    return pd.DataFrame(rows)


def remove_table(motions):
    """가장 가까웠던 학습 영상을 하나씩 빼고 최종 모델과 같은 방법으로 학습 (시드 3개) → 직접 찍은 영상별 조각 정확도"""
    cfg = {**f.BASE, **f.FINAL}
    X, who = my_clips(motions, cfg)
    rows = []
    for gone in [None] + REMOVE:
        train = [n for n in f10.clip_names(f10.TRAIN_SETS[26]) if f.source_of(n) != gone]
        hit = {name: 0 for name in motions}
        for seed in f.SEEDS:
            Xtr, ytr, _ = f.make_set(train, cfg, True, np.random.default_rng(seed))
            prob, _, _ = f.train_predict(Xtr, ytr, X, cfg, seed)
            for name in motions:
                p = f10.average_neighbors(prob[who == name])
                hit[name] += int((p.argmax(1) == f.CLASSES.index(f1.class_of(name))).sum())
        n = {name: int((who == name).sum()) * len(f.SEEDS) for name in motions}
        rows.append({"학습에서 뺀 영상": gone or "없음 (26개 모두)", "학습 영상 수": len({f.source_of(x) for x in train}),
                     **{name: hit[name] / n[name] for name in motions}, "전체 조각 정확도": sum(hit.values()) / sum(n.values())})
    return pd.DataFrame(rows)


def figure(clips, by_video):
    """영상별 조각 정확도(세 모델)와 최종 모델의 시간에 따른 예측"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    import f6_make_figures as g
    g.setup()
    names = sorted(by_video["영상"], key=lambda n: (f.CLASSES.index(f1.class_of(n)), n))
    table = by_video.set_index("영상")
    label_of = lambda n: f"{g.KO[f1.class_of(n)]}\n{VIEW.get(n, n)}" if n in VIEW else n
    fig = plt.figure(figsize=(12.2, max(3.3, 1.5 + 0.62 * len(names))))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.75], wspace=0.3, left=0.105, right=0.985, top=0.86, bottom=0.2)

    ax = fig.add_subplot(gs[0, 0])
    style = {"베이스라인": dict(marker="o", ms=8, mfc="white", mec=g.GRAY, mew=1.8), "평가 때 최종": dict(marker="s", ms=8, mfc="white", mec=g.INK, mew=1.8),
             "최종": dict(marker="o", ms=10, mfc=g.INK, mec="white", mew=1.2)}
    note = {"베이스라인": "베이스라인 (학습 12개)", "평가 때 최종": "평가 때 최종 (학습 12개)", "최종": "최종 (학습 26개)"}
    for row, name in enumerate(names):
        vals = [table.loc[name, f"{m} 조각 정확도"] for m in MODELS]
        ax.plot([min(vals), max(vals)], [row, row], color=g.LINE, lw=2.5, zorder=1)
        for m, v in zip(MODELS, vals):
            ax.plot(v, row, ls="", zorder=3 if m == "최종" else 2, **style[m])
        v = table.loc[name, "최종 조각 정확도"]
        ax.annotate(f"{v:.0%}", (v, row), xytext=(0, -13), textcoords="offset points", ha="center", va="top", fontsize=9, fontweight="bold", color=g.INK)
    ax.set_yticks(range(len(names)), [label_of(n) for n in names]); ax.set_ylim(len(names) - .45, -.55)
    ax.set_xlim(-.04, 1.04); ax.set_xticks([0, .25, .5, .75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("맞힌 조각의 비율 (시드 3개 합계)"); ax.tick_params(axis="y", length=0)
    g.grid(ax, "x"); ax.spines["left"].set_visible(False)
    ax.set_title("직접 찍은 영상별 정확도")
    ax.legend(handles=[Line2D([], [], ls="", label=note[m], **style[m]) for m in MODELS], loc="upper center", bbox_to_anchor=(.42, -.2), ncol=3,
              columnspacing=1.0, handletextpad=.2, fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    final = clips[clips["모델"] == "최종"]
    half = f.FINAL["seq"] / 30 / 2
    for row, name in enumerate(names):
        for seed in f.SEEDS:
            for _, c in final[(final["영상"] == name) & (final["시드"] == seed)].iterrows():
                ax.add_patch(Rectangle((c["시작초"] + half - .25, row + (seed - 1) * .26 - .12), .5, .24, facecolor=g.CLS_COLOR[c["예측"]], edgecolor="white", lw=.6))
    ax.set_xlim(0, max(1.0, float(final["시작초"].max()) + 2 * half + .2)); ax.set_ylim(len(names) - .45, -.55)
    ax.set_yticks(range(len(names)), [label_of(n) for n in names]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("영상 속 시각 (초, 조각의 가운데)")
    ax.set_title("최종 모델의 시간에 따른 예측 (영상마다 세 줄 = 시드 0, 1, 2)")
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=g.CLS_COLOR[c], label=g.KO[c]) for c in f.CLASSES], loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3)
    g.save(fig, "my_test")


def figure_cause(meas):
    """직접 찍은 영상의 동작 크기가 학습 영상의 어디쯤인지: 작은 점 = 학습 영상의 구간, 큰 표시 = 직접 찍은 영상"""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import f6_make_figures as g
    g.setup()
    cols = MEASURES[:4]
    title = {"관절 속도(m/s)": "관절이 움직이는 속도 (m/s)", "가장 굽힌 무릎 각도(도)": "가장 굽힌 무릎 각도 (도, 180 = 다 폄)",
             "손목 최고 높이(어깨 기준, m)": "손목 최고 높이 (어깨 기준, m)", "골반 너비 추정(m)": "추정된 골반 너비 (m)"}
    train, mine = meas[meas["구분"] == "학습 영상"], meas[meas["구분"] == "직접 찍은 영상"]
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 2.75))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.86, bottom=0.3, wspace=0.14)
    rng = np.random.default_rng(0)
    for k, (ax, col) in enumerate(zip(axes, cols)):
        for row, c in enumerate(f.CLASSES):
            t = train[train["클래스"] == c]
            ax.scatter(t[col], row + rng.uniform(-.2, .2, len(t)), s=20, color=g.CLS_COLOR[c], alpha=.55, lw=0, zorder=2)
            for _, m in mine[mine["클래스"] == c].iterrows():
                side = m["찍은 방향"] == "옆"
                ax.scatter(m[col], row, s=120, marker="D", facecolor="white" if side else g.INK, edgecolor=g.INK, lw=1.8, zorder=4)
        ax.set_ylim(2.6, -.6); ax.set_yticks(range(3), [g.KO[c] for c in f.CLASSES] if k == 0 else []); ax.tick_params(axis="y", length=0)
        ax.set_title(title[col], fontsize=9.5); g.grid(ax, "x"); ax.spines["left"].set_visible(False)
    fig.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=g.GRAY, label="학습 영상 26개의 구간 (색 = 클래스)"),
                        Line2D([], [], ls="", marker="D", ms=9, mfc=g.INK, mec=g.INK, label="직접 찍은 영상, 대각선 앞"),
                        Line2D([], [], ls="", marker="D", ms=9, mfc="white", mec=g.INK, mew=1.8, label="직접 찍은 영상, 옆")],
               loc="lower center", ncol=3, bbox_to_anchor=(.5, .01))
    g.save(fig, "my_cause")


def main():
    MY_DIR.mkdir(parents=True, exist_ok=True)
    f1.VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    odd = [p.name for p in MY_DIR.iterdir() if p.suffix.lower() in f7.VIDEO_EXT and p.stem not in f7.my_names()]
    if odd:
        print(f"이름을 바꿔야 예측할 수 있습니다 ('클래스_번호', 번호는 21 부터. 예: lunge_21.mp4): {odd}")
    names = f7.my_names()
    if not names:
        print(f"영상이 없습니다. {MY_DIR} 에 '클래스_번호.mp4' 이름으로 넣고 다시 실행하세요.")
        return
    motions, info = {}, {}
    for name in names:
        raw, refined, hidden = extract(name)
        if len(raw) < f.FINAL["seq"]:
            print(f"{name}: {len(raw)}프레임이라 너무 짧습니다 (2초 이상 필요)")
            continue
        motions[name] = {"raw": raw, "refined": refined}
        info[name] = {"sec": round(len(raw) / 30, 1), "hidden": hidden}
    if not motions:
        return
    clips, fast = evaluate(motions)
    by_model, by_video = summarize(clips, info)
    by_view, by_speed, meas = view_table(clips), speed_table(fast), measure_table(motions)
    near, removed = nearest_table(motions), remove_table(motions)
    OUT.mkdir(exist_ok=True)
    clips.round(3).to_csv(OUT / "my_test_clips.csv", index=False, encoding="utf-8-sig")
    by_model.round(3).to_csv(OUT / "my_test.csv", index=False, encoding="utf-8-sig")
    by_video.round(3).to_csv(OUT / "my_videos.csv", index=False, encoding="utf-8-sig")
    by_view.round(3).to_csv(OUT / "my_by_view.csv", index=False, encoding="utf-8-sig")
    by_speed.round(3).to_csv(OUT / "my_speed.csv", index=False, encoding="utf-8-sig")
    meas.round(3).to_csv(OUT / "my_measure.csv", index=False, encoding="utf-8-sig")
    near.round(2).to_csv(OUT / "my_nearest.csv", index=False, encoding="utf-8-sig")
    removed.round(3).to_csv(OUT / "my_remove.csv", index=False, encoding="utf-8-sig")
    figure(clips, by_video)
    figure_cause(meas)
    if SAVE_VIDEO:
        for name in motions:
            if (f1.VIDEO_DIR / f"{name}.mp4").exists():
                out = f7.Writer(ROOT / "data" / "output" / f"my_{name}.mp4")
                f7.play(out, [name], "final26", answer=f1.class_of(name))
                out.close()

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n[영상별]")
    print(by_video.round(3).to_string(index=False))
    print("\n[모델별, 시드 3개]")
    print(by_model.round(3).to_string(index=False))
    for label in MODELS:
        s, t = clips[clips["모델"] == label], by_model[by_model["모델"] == label]
        print(f"\n[{label}] 조각 정확도 {(s['정답'] == s['예측']).mean():.3f} (시드별 {t['조각 정확도'].min():.3f}~{t['조각 정확도'].max():.3f}), "
              f"맞힌 영상 평균 {t['맞힌 영상'].mean():.1f}/{t['영상 수'].iloc[0]}")
        print(pd.crosstab(s["정답"], s["예측"]).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_string())
    s = clips[clips["모델"] == "최종"]
    print(f"\n최종 모델에서 앞뒤 조각과 평균하기 전의 조각 정확도: {(s['정답'] == s['평균 전 예측']).mean():.3f}")
    print("\n[찍은 방향별 예측, 최종 모델]")
    print(by_view.round(3).to_string(index=False))
    print("\n[원인 확인 1: 좌표를 빠르게 바꿔서 최종 모델로 예측한 조각 정확도]")
    print(by_speed.round(3).to_string(index=False))
    print("\n[원인 확인 2: 동작의 빠르기와 크기. 직접 찍은 영상과 학습 영상의 클래스 평균]")
    print(meas[meas["구분"] != "학습 영상"].drop(columns=["구분"]).round(2).to_string(index=False))
    print("\n[원인 확인 3: 직접 찍은 조각과 가장 가까운 학습 조각]")
    print(near.round(2).to_string(index=False))
    print("\n[원인 확인 4: 가장 가까웠던 학습 영상을 하나 빼고 다시 학습했을 때의 조각 정확도]")
    print(removed.round(3).to_string(index=False))
    print("\n저장된 최종 모델(final26_mlp.pth)과 시드 0 의 예측이 같은가:", "예" if same_as_saved(clips, motions) else "아니오")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
