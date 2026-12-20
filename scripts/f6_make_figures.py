# -*- coding: utf-8 -*-
"""
[기말 6단계] 보고서에 넣을 그래프 만들기  (▶ Run)
  f3, f4, f5 가 저장한 results/*.csv 를 읽어서 그리기만 한다. (학습 곡선만 p3_train_mlp.py 를 한 번 실행)
결과: results/figures/*.png
"""
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

import f3_experiments as f

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "results" / "figures"

BLUE, ORANGE, GREEN = "#0068B7", "#E8710A", "#1A9E77"        # 데드리프트, 런지, 스쿼트 클린
CLS_COLOR = dict(zip(f.CLASSES, [BLUE, ORANGE, GREEN]))
KO = {"deadlift": "데드리프트", "lunge": "런지", "squat_clean": "스쿼트 클린"}
GRAY, INK, SUB, LINE = "#9AA5B1", "#1F2933", "#52606D", "#E1E6EB"
BASE_NAME = "0. 베이스라인 (후처리 O, 1초, 위치, MLP)"
STEPS = [(BASE_NAME, "베이스라인"), ("10. 몸 방향을 정면으로 맞춤", "+ 정면 맞춤"), ("10-7. 정면 맞춤 + 좌우 반전", "+ 좌우 반전"),
         ("10-9. 정면 맞춤 + 좌우 반전 + 2초", "+ 2초 조각"), ("10-11. 정면 맞춤 + 좌우 반전 + 2초 + 후처리 없음", "후처리 뺌\n(최종)")]
BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (24, 26),
         (26, 28), (27, 29), (29, 31), (28, 30), (30, 32)]


def setup():
    have = {x.name for x in font_manager.fontManager.ttflist}
    font = next((n for n in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR") if n in have), None)
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "text.color": INK, "axes.labelcolor": SUB,
                         "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": "#B8C2CC", "axes.linewidth": .8,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
                         "savefig.dpi": 220, "figure.dpi": 110})


def csv(name):
    return pd.read_csv(RES / name, encoding="utf-8-sig")


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", facecolor="white")
    plt.close(fig)
    print("저장:", f"results/figures/{name}.png")


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=LINE, lw=.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------
def confusion(ax, true, pred, title):
    """행 = 정답, 열 = 예측. 색은 행 안에서의 비율, 글자는 조각 수와 비율"""
    cm = pd.crosstab(true, pred).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_numpy()
    r = cm / cm.sum(1, keepdims=True)
    ax.imshow(r, cmap=LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#CFE3F4", BLUE]), vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i - .08, f"{cm[i, j]}", ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if r[i, j] > .7 else INK)
            ax.text(j, i + .24, f"{r[i, j]:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if r[i, j] > .7 else SUB)
    names = [KO[c] for c in f.CLASSES]
    ax.set_xticks(range(3), names); ax.set_yticks(range(3), names)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.set_title(title)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 3), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_confusion():
    a, b, t = csv("experiments_clips.csv"), csv("experiments_final_clips.csv"), csv("final_test_clips.csv")
    a, b = a[a["실험"] == BASE_NAME], b[b["실험"] == "최종"]
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5), layout="constrained")
    confusion(ax[0], a["정답"], a["예측"], f"베이스라인  (조각 정확도 {(a['정답'] == a['예측']).mean():.3f})")
    confusion(ax[1], b["정답"], b["예측"], f"최종 모델  (조각 정확도 {(b['정답'] == b['예측']).mean():.3f})")
    save(fig, "confusion_cv")
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.5), layout="constrained")
    for x, (k, n) in zip(ax, [("베이스라인", "베이스라인"), ("최종", "최종 모델")]):
        s = t[t["모델"] == k]
        acc = s.assign(ok=s["정답"] == s["예측"]).groupby("시드")["ok"].mean().mean()
        confusion(x, s["정답"], s["예측"], f"{n}  (조각 정확도 {acc:.3f})")
    save(fig, "confusion_test")


def fig_confusion_steps():
    """실험 단계마다의 혼동 행렬 (교차검증, 시드 3개 합계). 주황 테두리 = 그 단계에서 가장 많이 틀린 칸.
    앞 단계에서 가장 많이 틀린 칸이 다음 단계에서 줄었는지, 다른 칸이 늘지 않았는지 한눈에 비교한다."""
    from matplotlib.patches import Rectangle
    a, b = csv("experiments_clips.csv"), csv("experiments_final_clips.csv")
    panels = [(a[a["실험"] == k], n.replace("\n", " ")) for k, n in STEPS]
    panels.append((b[b["실험"] == "최종에서 MLP를 LSTM으로"], "LSTM으로 바꿈"))
    fig, axes = plt.subplots(2, 3, figsize=(6.1, 3.25), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#CFE3F4", BLUE])
    names = [KO[c] for c in f.CLASSES]
    for k, (ax, (s, name)) in enumerate(zip(axes.ravel(), panels)):
        cm = pd.crosstab(s["정답"], s["예측"]).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_numpy()
        r = cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        off = cm.astype(float)
        np.fill_diagonal(off, -1)
        for i in range(3):
            for j in range(3):
                worst = off[i, j] == off.max()
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9.5, fontweight="bold" if i == j or worst else "normal",
                        color="white" if r[i, j] > .7 else INK)
                if worst:
                    ax.add_patch(Rectangle((j - .46, i - .44), .92, .88, fill=False, edgecolor=ORANGE, lw=1.8))
        ax.set_title(f"{name}  {(s['정답'] == s['예측']).mean():.3f}", fontsize=9, pad=3)
        ax.set_xticks(range(3), names if k >= 3 else [], fontsize=8.3); ax.set_yticks(range(3), names if k % 3 == 0 else [], fontsize=8.3)
        ax.tick_params(length=0)
        ax.set_xticks([.5, 1.5], minor=True); ax.set_yticks([.5, 1.5], minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    save(fig, "confusion_steps")


def fig_steps():
    t = csv("experiments.csv").set_index("실험")
    acc = [t.loc[k, "조각 정확도"] for k, _ in STEPS]; err = [t.loc[k, "±"] for k, _ in STEPS]
    fig, ax = plt.subplots(figsize=(5.6, 3.1), layout="constrained")
    ax.bar(range(5), acc, yerr=err, width=.56, color=[GRAY] + ["#7FB3DB"] * 3 + [BLUE], error_kw=dict(ecolor=INK, lw=1, capsize=3))
    for i, v in enumerate(acc):
        ax.text(i, v + .03, f"{v:.3f}", ha="center", fontweight="bold", fontsize=11)
        n = t.loc[STEPS[i][0], "맞힌 영상 수(평균)"]
        ax.text(i, .05, f"영상\n{n:.0f}/12" if n == int(n) else f"영상\n{n:.1f}/12", ha="center", fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(range(5), [n for _, n in STEPS]); ax.set_ylim(0, 1.1); ax.set_ylabel("교차검증 조각 정확도"); grid(ax)
    ax.tick_params(axis="x", length=0, labelcolor=INK)
    save(fig, "steps")


def fig_by_video():
    v = csv("experiments_by_video.csv").pivot(index="원본", columns="실험", values="조각 정확도")[[k for k, _ in STEPS]]
    fig, ax = plt.subplots(figsize=(5.4, 4.1), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("b", ["#F3D9C6", "#FFFFFF", "#9CC5E6", BLUE])
    ax.imshow(v.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(v.shape[0]):
        for j in range(5):
            x = v.iloc[i, j]
            ax.text(j, i, f"{100 * x:.0f}", ha="center", va="center", fontsize=10, color="white" if x > .85 else INK,
                    fontweight="bold" if x < .34 else "normal")
    ax.set_xticks(range(5), [n for _, n in STEPS]); ax.set_yticks(range(12), v.index)
    ax.xaxis.tick_top(); ax.tick_params(length=0, labelcolor=INK)
    for y in (3.5, 7.5):
        ax.axhline(y, color="white", lw=5)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, "by_video")


def fig_robustness():
    t = csv("extra_robustness.csv")
    K = ["보는 방향 회전(도)", "카메라 위아래 기울기(도)", "동작 속도(배)", "다리 좌표 오차(cm)"]
    X = ["영상 속 사람을 돌린 각도 (도)", "위에서 내려다봄  ←  (도)  →  아래에서 올려다봄", "동작 속도 (배)", "무릎 아래 좌표 오차 (cm)"]
    fig, ax = plt.subplots(1, 4, figsize=(12.2, 2.65), layout="constrained", sharey=True)
    for a, k, x in zip(ax, K, X):
        for m, c in (("베이스라인", GRAY), ("최종", BLUE)):
            s = t[(t["조건"] == k) & (t["모델"] == m)].sort_values("값")
            a.plot(s["값"], s["조각 정확도"], color=c, lw=2, marker="o", ms=6, mec="white", mew=1.2, label="최종 모델" if m == "최종" else m)
            if m == "최종":
                for _, r in s.iterrows():
                    if k.startswith("보는") and r["값"] not in (0, 315): continue
                    a.text(r["값"], r["조각 정확도"] + .045, f"{r['조각 정확도']:.2f}", ha="center", fontsize=8.5, color=INK)
        a.set_xlabel(x); a.set_xticks(sorted(t[t["조건"] == k]["값"].unique())); a.set_ylim(0, 1.12); grid(a)
        if k.startswith("보는"): a.set_xticks([0, 90, 180, 270])
        if k.startswith("동작"): a.set_xticks([.5, 1, 1.5, 2])
    for a, s in zip(ax, ["보는 방향", "카메라 높이(기울기)", "동작 속도", "가려진 다리"]):
        a.set_title(s)
    ax[0].set_ylabel("교차검증 조각 정확도"); ax[0].legend(loc="lower left", fontsize=9)
    save(fig, "robustness")


def fig_rotation_by_class():
    """베이스라인: 같은 동작을 회전만 시켰을 때 클래스별 정확도가 어떻게 바뀌는가"""
    t = csv("extra_robustness.csv")
    t = t[t["조건"] == "보는 방향 회전(도)"]
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.75), layout="constrained", sharey=True)
    for a, m, n in zip(ax, ("베이스라인", "최종"), ("베이스라인: 돌리면 답이 바뀜", "최종 모델: 돌려도 같음")):
        s = t[t["모델"] == m].sort_values("값")
        for c in f.CLASSES:
            a.plot(s["값"], s[c], color=CLS_COLOR[c], lw=2, marker=dict(zip(f.CLASSES, "osD"))[c], ms=6, mec="white", mew=1, label=KO[c])
        a.set_title(n); a.set_xticks([0, 90, 180, 270]); a.set_xlabel("사람을 돌린 각도 (도)"); a.set_ylim(0, 1.06); grid(a)
    ax[0].set_ylabel("클래스별 정확도"); ax[1].legend(loc="lower center", ncols=1, fontsize=9.5)
    save(fig, "rotation_by_class")


def hbar(ax, names, vals, errs, colors):
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, xerr=errs, color=colors, height=.6, error_kw=dict(ecolor=INK, lw=1, capsize=2.5))
    for i, v, e in zip(y, vals, errs):
        ax.text(v + e + .012, i, f"{v:.3f}", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(y, names); ax.tick_params(axis="y", length=0, labelcolor=INK); ax.set_xlim(0, 1.12); grid(ax, "x")
    ax.set_xlabel("교차검증 조각 정확도")


def fig_ablation():
    t = csv("experiments_final.csv").set_index("실험")
    order = [("최종", "최종 모델"), ("최종에서 팔(팔꿈치~손)을 뺌", "팔 좌표를 뺌"), ("최종에서 MLP를 LSTM으로", "MLP → LSTM"),
             ("최종에 전체 후처리(p1_2+p1_3)를 더함", "후처리를 넣음"), ("최종에서 2초를 1초로", "2초 → 1초"),
             ("최종에서 영상 자르기를 뺌", "영상을 자르지 않음"), ("최종에서 정면 맞춤을 뺌", "정면 맞춤을 뺌"), ("최종에서 좌우 반전을 뺌", "좌우 반전을 뺌")]
    fig, ax = plt.subplots(figsize=(5.8, 3.3), layout="constrained")
    hbar(ax, [n for _, n in order], [t.loc[k, "조각 정확도"] for k, _ in order], [t.loc[k, "±"] for k, _ in order], [BLUE] + ["#7FB3DB"] * 7)
    save(fig, "ablation")


def fig_postprocess():
    t = csv("extra_postprocess.csv")
    ko = [s.replace("최종 + ", "+ ") for s in t["실험"]]
    fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
    hbar(ax, ko, t["조각 정확도"], t["±"], [BLUE] + ["#7FB3DB"] * 5 + [ORANGE] * 2)
    save(fig, "postprocess")


def fig_learning_curve():
    """p3_train_mlp.py 를 그대로 실행해서 출력된 손실을 그림 (검증 영상을 한 번만 나눈 경우)"""
    out = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / "p3_train_mlp.py")], capture_output=True, text=True, encoding="utf-8").stdout
    num = re.findall(r"Epoch (\d+)/\d+ \| Train Loss: ([\d.]+) \| Train Acc: ([\d.]+) \| Val Loss: ([\d.]+) \| Val Acc: ([\d.]+)", out)
    t = pd.DataFrame(num, columns=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"]).astype(float)
    t.to_csv(RES / "p3_learning_curve.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.5), layout="constrained")
    for a, k, n in zip(ax, ("loss", "acc"), ("손실", "정확도")):
        for s, c, l in (("train", GRAY, "학습"), ("val", ORANGE, "검증")):
            y = t[f"{s}_{k}"]
            a.plot(t["epoch"], y, color=c, lw=2)
            a.text(30.6, y.iloc[-1], f"{l} {y.iloc[-1]:.2f}", va="center", fontsize=9.5)
        a.set_title(n); a.set_xlabel("epoch"); a.set_xlim(1, 41); a.set_xticks([1, 10, 20, 30]); grid(a)
    ax[1].set_ylim(0, 1.08)
    save(fig, "learning_curve")


def fig_class_curves():
    """라벨 기준이 좌표에 나타나는지: 무릎 각도, 손 높이, 두 발의 앞뒤 거리"""
    ex = [("deadlift", "deadlift_02a"), ("lunge", "lunge_02"), ("squat_clean", "squat_clean_02a")]
    fig, ax = plt.subplots(1, 3, figsize=(8.2, 2.45), layout="constrained")
    for c, n in ex:
        m = np.load(f.PROCESSED / f"{n}_raw.npy")[:115]
        hip = (m[:, 24] - m[:, 23]).mean(0)
        r = f.rotate_y(m, np.arctan2(hip[2], hip[0]))
        t = np.arange(len(m)) / 30
        knee = f.joint_angles(m)[:, :2].min(1) * 180
        hand = 100 * (m[:, [15, 16], 1].mean(1) - m[:, [11, 12], 1].mean(1))
        feet = 100 * np.abs(r[:, 27, 2] - r[:, 28, 2])
        for a, y in zip(ax, (knee, hand, feet)):
            a.plot(t, y, color=CLS_COLOR[c], lw=2, label=KO[c])
    for a, s, yl in zip(ax, ["더 굽힌 무릎의 각도", "손 높이 (어깨 기준)", "두 발의 앞뒤 거리"], ["도", "cm", "cm"]):
        a.set_title(s); a.set_ylabel(yl); a.set_xlabel("시간 (초)"); a.set_xticks([0, 1, 2, 3]); grid(a)
    ax[1].axhline(0, color=SUB, lw=.8, ls="--")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, fontsize=10)
    save(fig, "class_curves")


def draw(ax, p, color=None, top=False, lw=2):
    """골격 한 프레임. top=True 이면 위에서 내려다본 모습. 왼쪽 파랑, 오른쪽 빨강"""
    x, y = p[:, 0], (-p[:, 2] if top else p[:, 1])
    for a, b in BONES:
        c = "#7B8794" if (a, b) in ((11, 12), (23, 24)) or (a % 2) != (b % 2) else ("#2F6DB5" if a % 2 else "#D64545")
        ax.plot([x[a], x[b]], [y[a], y[b]], color=c, lw=lw, solid_capstyle="round")
    ax.scatter(x[0], y[0], s=34 * lw / 2, color="#7B8794", zorder=3)
    ax.set_aspect("equal"); ax.axis("off")


def fig_align():
    """정면 맞춤 전후. 두 줄 모두 같은 위치(비스듬한 앞)에서 본 모습이라 몸 방향만 비교하면 된다"""
    ex = [("lunge_01", "왼쪽을 봄"), ("lunge_03", "오른쪽을 봄"), ("deadlift_01", "왼쪽 대각선")]
    fig, ax = plt.subplots(2, 3, figsize=(5.0, 3.5), layout="constrained")
    for j, (n, d) in enumerate(ex):
        m = np.load(f.PROCESSED / f"{n}_raw.npy")
        k = int(np.clip(f.joint_angles(m)[:, :2].min(1).argmin(), 30, len(m) - 31))
        w = m[k - 30:k + 30]
        r = f.to_feature(w, "align").reshape(60, 33, 3)
        for i, q in enumerate((w, r)):
            draw(ax[i, j], f.rotate_y(q, np.deg2rad(60))[30])
            ax[i, j].set_xlim(-.62, .62); ax[i, j].set_ylim(-.66, .62)
        ax[0, j].set_title(f"{n}\n({d})", fontsize=9.5, loc="center", fontweight="normal")
    for i, s in enumerate(("원본", "맞춘 뒤")):
        ax[i, 0].text(-.05, .5, s, rotation=90, transform=ax[i, 0].transAxes, ha="right", va="center", fontsize=10.5, fontweight="bold")
    save(fig, "align")


def fig_failure():
    """테스트 영상 deadlift_05: 시간에 따른 예측 확률과 무릎 각도 (조각의 가운데 시각 기준, 시드 3개 평균)"""
    t = csv("final_test_clips.csv")
    t = t[(t["모델"] == "최종") & (t["원본"] == "deadlift_05")]
    p = t.groupby("시작초")[f.CLASSES].mean()
    m = np.load(f.PROCESSED / "deadlift_05_raw.npy")
    fig, ax = plt.subplots(2, 1, figsize=(6.6, 3.5), layout="constrained", sharex=True, height_ratios=[1.5, 1])
    x = p.index + 1
    for c in f.CLASSES:
        ax[0].plot(x, p[c], color=CLS_COLOR[c], lw=2, marker=dict(zip(f.CLASSES, "osD"))[c], ms=6, mec="white", mew=1, label=KO[c])
    bad = p[p.idxmax(axis=1) != "deadlift"].index
    for a in ax:
        for b in bad:
            a.axvspan(b + .75, b + 1.25, color="#FBE3D3", lw=0, zorder=0)
        grid(a)
    ax[0].set_ylabel("예측 확률"); ax[0].set_ylim(-.03, 1.05); ax[0].legend(ncols=3, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=9.5)
    ang = f.joint_angles(m) * 180
    ax[1].plot(np.arange(len(m)) / 30, ang[:, 2:4].mean(1), color=INK, lw=2)
    ax[1].set_ylabel("엉덩이 각도 (도)"); ax[1].set_xlabel("영상 시각 (초)"); ax[1].set_ylim(0, 190); ax[1].set_yticks([0, 90, 180]); ax[1].set_xlim(0, 11.8)
    save(fig, "failure_deadlift_05")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    setup()
    for fn in (fig_confusion, fig_confusion_steps, fig_steps, fig_by_video, fig_robustness, fig_rotation_by_class, fig_ablation,
               fig_postprocess, fig_class_curves, fig_align, fig_failure, fig_learning_curve):
        fn()
