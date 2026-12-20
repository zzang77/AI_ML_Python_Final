# -*- coding: utf-8 -*-
"""
[기말 11단계] 서술형 평가 이후 추가 실험의 그래프  (▶ Run)
  f10 이 저장한 results/more_*.csv 를 읽어서 그리기만 한다. 유니티 그림(data/unity_frames)이 있으면 그것도 묶어서 저장한다.
결과: results/figures/more_*.png, unity_*.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import f3_experiments as f
import f6_make_figures as g
from f6_make_figures import BLUE, ORANGE, GRAY, INK, SUB, KO, csv, save, grid

ROOT = Path(__file__).resolve().parent.parent
UNITY = ROOT / "data" / "unity_frames"
LIGHT = "#7FB3DB"
T12, T26 = "최종 설정, 학습 12개", "최종 설정, 학습 26개"


def confusion_panel(ax, s, title, left=True, bottom=True):
    """행 = 정답, 열 = 예측. 주황 테두리 = 가장 많이 틀린 칸"""
    cm = pd.crosstab(s["정답"], s["예측"]).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_numpy()
    r = cm / cm.sum(1, keepdims=True)
    ax.imshow(r, cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#CFE3F4", BLUE]), vmin=0, vmax=1, aspect="auto")
    off = cm.astype(float)
    np.fill_diagonal(off, -1)
    for i in range(3):
        for j in range(3):
            worst = off[i, j] == off.max()
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=10, fontweight="bold" if i == j or worst else "normal",
                    color="white" if r[i, j] > .7 else INK)
            if worst:
                ax.add_patch(Rectangle((j - .46, i - .44), .92, .88, fill=False, edgecolor=ORANGE, lw=1.8))
    names = [KO[c] for c in f.CLASSES]
    ax.set_title(title, fontsize=9.2, pad=4)
    ax.set_xticks(range(3), names if bottom else [], fontsize=8.3); ax.set_yticks(range(3), names if left else [], fontsize=8.3)
    ax.tick_params(length=0)
    ax.set_xticks([.5, 1.5], minor=True); ax.set_yticks([.5, 1.5], minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def acc(s):
    return (s["정답"] == s["예측"]).mean()


def fig_confusion():
    """같은 테스트 영상 18개로 본 혼동 행렬: 테스트 영상을 늘리기 전(3개)과 후, 학습 영상을 늘리기 전과 후"""
    c = csv("more_test_clips.csv")
    old = c["원본"].isin(f.TEST_SOURCES)
    a, b = c[c["실험"] == T12], c[c["실험"] == T26]
    panels = [(a[old[a.index]], "테스트 3개\n학습 12개"), (a, "테스트 18개\n학습 12개"), (b, "테스트 18개\n학습 26개")]
    # 세 칸을 한 장으로, 그리고 실험마다 전후 두 칸씩 따로 저장 (실험 6 = 테스트 영상을 늘림, 실험 7 = 학습 영상을 늘림)
    for file, pick in (("more_confusion", panels), ("more_confusion_test", panels[:2]), ("more_confusion_train", panels[1:])):
        fig, axes = plt.subplots(1, len(pick), figsize=(2.13 * len(pick), 2.05), layout="constrained")
        for k, (ax, (s, name)) in enumerate(zip(axes, pick)):
            confusion_panel(ax, s, f"{name}  {acc(s):.3f}", left=k == 0)
        save(fig, file)


def fig_by_video():
    """테스트 영상 18개의 영상별 조각 정확도(%). × = 시드 3개 모두 영상의 답을 틀림"""
    v = csv("more_test_videos.csv")
    cols = [("베이스라인 설정, 학습 12개", "베이스라인\n학습 12개"), (T12, "최종 설정\n학습 12개"),
            ("최종 설정, 학습 18개", "최종 설정\n학습 18개"), (T26, "최종 설정\n학습 26개")]
    order = [s for c in f.CLASSES for s in sorted(v[v["정답"] == c]["원본"].unique())]
    a = v.pivot(index="원본", columns="실험", values="조각 정확도").loc[order, [k for k, _ in cols]]
    w = v.pivot(index="원본", columns="실험", values="영상을 맞힌 시드 수").loc[order, [k for k, _ in cols]]
    fig, ax = plt.subplots(figsize=(4.5, 5.0), layout="constrained")
    ax.imshow(a.to_numpy(), aspect="auto", cmap=LinearSegmentedColormap.from_list("b", ["#F3D9C6", "#FFFFFF", "#9CC5E6", BLUE]), vmin=0, vmax=1)
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            x = a.iloc[i, j]
            ax.text(j, i, f"{100 * x:.0f}" + (" ×" if w.iloc[i, j] == 0 else ""), ha="center", va="center", fontsize=9.5,
                    color="white" if x > .85 else INK, fontweight="bold" if x < .34 else "normal")
    ax.set_xticks(range(len(cols)), [n for _, n in cols], fontsize=9); ax.set_yticks(range(len(order)), order, fontsize=9)
    ax.xaxis.tick_top(); ax.tick_params(length=0, labelcolor=INK)
    for y in (5.5, 11.5):
        ax.axhline(y, color="white", lw=5)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "more_by_video")


def fig_learning():
    """학습 영상 수에 따른 테스트 영상 18개의 조각 정확도. 점 = 시드 하나, 선 = 평균"""
    c = csv("more_test_clips.csv")
    by = c.groupby(["실험", "시드"]).apply(acc, include_groups=False)
    fig, ax = plt.subplots(figsize=(4.3, 2.9), layout="constrained")
    series = [("최종 설정", BLUE, [(12, T12), (18, "최종 설정, 학습 18개"), (26, T26)]),
              ("베이스라인 설정", GRAY, [(12, "베이스라인 설정, 학습 12개"), (26, "베이스라인 설정, 학습 26개")])]
    for name, color, pts in series:
        xs = [x for x, _ in pts]; m = [by[k].mean() for _, k in pts]
        ax.plot(xs, m, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.2, zorder=3)
        for x, (_, k) in zip(xs, pts):
            ax.scatter([x] * len(by[k]), by[k], s=9, color=color, alpha=.45, zorder=2)
        for x, v in zip(xs, m):
            ax.text(x, v + .035, f"{v:.3f}", ha="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(26.9, m[-1], name, va="center", fontsize=9.5, color=INK)
    ax.set_xticks([12, 18, 26]); ax.set_xlim(10, 33.5); ax.set_ylim(.4, 1.02)
    ax.set_xlabel("학습 영상 수"); ax.set_ylabel("테스트 18개 조각 정확도"); grid(ax)
    save(fig, "more_learning")


def fig_ablation():
    """최종 설정에서 한 가지를 되돌렸을 때 정확도가 얼마나 변하는가: 학습 영상 12개일 때와 26개일 때"""
    a, b, t = csv("experiments_final.csv").set_index("실험")["조각 정확도"], csv("more_cv.csv").set_index("실험")["조각 정확도"], csv("more_test.csv").set_index("실험")["조각 정확도"]
    items = [("정면 맞춤을 뺌", "최종에서 정면 맞춤을 뺌", "정면 맞춤을 뺌"), ("좌우 반전을 뺌", "최종에서 좌우 반전을 뺌", "좌우 반전을 뺌"),
             ("2초 → 1초", "최종에서 2초를 1초로", "2초를 1초로"), ("후처리를 넣음", "최종에 전체 후처리(p1_2+p1_3)를 더함", "전체 후처리를 넣음"),
             ("MLP → LSTM", "최종에서 MLP를 LSTM으로", "MLP를 LSTM으로"), ("팔 좌표를 뺌", "최종에서 팔(팔꿈치~손)을 뺌", "팔(팔꿈치~손)을 뺌")]
    groups = [("교차검증, 영상 12개", GRAY, [a[k] - a["최종"] for _, k, _ in items]),
              ("교차검증, 영상 26개", BLUE, [b[k] - b["최종 설정"] for _, _, k in items]),
              ("테스트 18개 (학습 26개)", LIGHT, [t[k.replace("팔(팔꿈치~손)을 뺌", "팔을 뺌") + ", 학습 26개"] - t[T26] for _, _, k in items])]
    fig, ax = plt.subplots(figsize=(5.6, 3.5), layout="constrained")
    y = np.arange(len(items))[::-1]
    for k, (name, color, vals) in enumerate(groups):
        yy = y + (1 - k) * .26
        ax.barh(yy, vals, height=.24, color=color, label=name)
        for v, p in zip(vals, yy):
            ax.text(v - .006 if v < 0 else v + .006, p, f"{v:+.3f}", va="center", ha="right" if v < 0 else "left", fontsize=8.3, color=INK)
    ax.axvline(0, color=INK, lw=.9)
    ax.set_yticks(y, [n for n, _, _ in items]); ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.set_xlim(-.27, .09); ax.set_xlabel("되돌렸을 때 조각 정확도의 변화"); grid(ax, "x")
    ax.legend(loc="lower left", fontsize=8.6, handlelength=1.2, borderaxespad=.2)
    save(fig, "more_ablation")


def fig_rotation():
    """테스트 영상의 사람을 세로축으로 돌렸을 때: 정면 맞춤을 한 모델과 뺀 모델 (둘 다 학습 영상 26개)"""
    t = csv("more_rotation.csv")
    fig, ax = plt.subplots(figsize=(3.9, 2.5), layout="constrained")
    for name, color, label in (("최종 설정", BLUE, "정면 맞춤"), ("정면 맞춤을 뺌", GRAY, "정면 맞춤을 뺌")):
        s = t[t["실험"] == name].sort_values("각도")
        ax.plot(s["각도"], s["조각 정확도"], color=color, lw=2, marker="o", ms=5.5, mec="white", mew=1)
        ax.text(322, s["조각 정확도"].iloc[-1], label, va="center", fontsize=9.3, color=INK)
    ax.set_xticks([0, 90, 180, 270]); ax.set_xlim(-10, 440); ax.set_ylim(.3, 1.02)
    ax.set_xlabel("테스트 영상의 사람을 돌린 각도 (도)"); ax.set_ylabel("조각 정확도"); grid(ax)
    save(fig, "more_rotation")


# ------------------------------------------------------------ 유니티 그림 묶기
def unity_frame(kind, name, frame):
    from PIL import Image
    files = sorted((UNITY / kind / name).glob("*.jpg"))
    return Image.open(files[min(frame, len(files) - 1)]).convert("RGB") if files else None


def crop(img, box=(.14, .08, .86, .98)):
    w, h = img.size
    return img.crop((int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)))


def split_frame(name):
    """런지에서 두 발이 앞뒤로 가장 많이 벌어진 프레임"""
    m = np.load(ROOT / "data" / "processed" / f"{name}_target.npy").reshape(-1, 33, 3)
    return int(np.linalg.norm((m[:, 27] - m[:, 28])[:, [0, 2]], axis=1).argmax())


def fig_unity_align():
    """정면 맞춤 전(영상에 찍힌 방향)과 후를 유니티 사람 모델로 비교. 화살표 = 가슴이 향하는 방향"""
    items = [("lunge_01", split_frame("lunge_01"), "lunge_01\n왼쪽을 봄"), ("lunge_03", split_frame("lunge_03"), "lunge_03\n오른쪽을 봄"),
             ("deadlift_06", 70, "deadlift_06\n정면"), ("lunge_12b", split_frame("lunge_12b"), "lunge_12\n뒤에서 찍음"),
             ("squat_clean_12", 98, "squat_clean_12\n오른쪽을 봄")]
    if unity_frame("original", items[0][0], 0) is None:
        print("유니티 그림이 없어 unity_align 을 건너뜀 (f12_unity_export.py 를 먼저 실행)")
        return
    fig, axes = plt.subplots(2, len(items), figsize=(7.4, 3.75), layout="constrained")
    for j, (name, k, label) in enumerate(items):
        for i, kind in enumerate(("original", "front")):
            ax = axes[i, j]
            ax.imshow(crop(unity_frame(kind, name, k))); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(label, fontsize=9, loc="center", pad=4)
        axes[0, 0].set_ylabel("영상에 찍힌 방향", fontsize=9.5, color=INK); axes[1, 0].set_ylabel("정면 맞춤 뒤", fontsize=9.5, color=INK)
    save(fig, "unity_align")


def catch_frame(name):
    """스쿼트 클린에서 바벨을 어깨에 받고 가장 낮게 앉은 프레임 (손이 어깨에서 15cm 안에 있는 프레임 중 골반이 가장 낮은 것)"""
    m = np.load(ROOT / "data" / "processed" / f"{name}_target.npy").reshape(-1, 33, 3)
    hand = m[:, [15, 16], 1].mean(1) - m[:, [11, 12], 1].mean(1)
    hip = np.where(hand > -.15, m[:, [23, 24], 1].mean(1), np.inf)
    return int(hip.argmin())


def fig_unity_failure():
    """틀린 장면을 유니티 사람 모델로 본 것 (정면 맞춤 뒤 = 모델이 보는 자세). 비교할 수 있게 맞힌 자세를 옆에 둔다"""
    items = [("lunge_08a", 52, "lunge_08 (런지)\n→ 스쿼트 클린으로 예측"), ("squat_clean_08", catch_frame("squat_clean_08"), "squat_clean_08\n바벨을 받은 자세"),
             ("squat_clean_10", 30, "squat_clean_10의 시작\n→ 데드리프트로 예측"), ("deadlift_12", 40, "deadlift_12\n바벨을 드는 자세"),
             ("deadlift_10", 200, "deadlift_10의 쉬는 구간\n→ 스쿼트 클린으로 예측")]
    if unity_frame("front", items[0][0], 0) is None:
        print("유니티 그림이 없어 unity_failure 를 건너뜀 (f12_unity_export.py 를 먼저 실행)")
        return
    fig, axes = plt.subplots(1, len(items), figsize=(7.4, 2.2), layout="constrained")
    for ax, (name, k, label) in zip(axes, items):
        ax.imshow(crop(unity_frame("front", name, k))); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(label, fontsize=8, loc="center", pad=4, color=ORANGE if "→" in label else INK)
    save(fig, "unity_failure")


def main():
    g.setup()
    fig_confusion(); fig_by_video(); fig_learning(); fig_ablation(); fig_rotation()
    fig_unity_align(); fig_unity_failure()


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
