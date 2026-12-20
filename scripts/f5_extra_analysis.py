# -*- coding: utf-8 -*-
"""
[기말 5단계] 추가 분석  (▶ Run, 약 10분)  ※ 최종 모델의 설정은 바꾸지 않는다. 왜 그런 결과가 나왔는지 확인하는 용도.

  A) 후처리를 넣으면 왜 떨어지는가: 최종 설정에 후처리를 한 단계씩만 넣어 본다           → results/extra_postprocess.csv
  B) 언제 실패하는가: 교차검증에서 빼 둔 영상을 일부러 바꿔서 넣어 본다                  → results/extra_robustness.csv
     (보는 방향 회전 / 카메라 위아래 기울기 / 동작 속도 / 다리 좌표 오차)
  학습 데이터는 그대로 두고 '평가할 때 넣는 좌표'만 바꾼다. 테스트 영상(05번)은 쓰지 않는다.
"""
import importlib
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import f3_experiments as f

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

# ------------------------------------------------------------
# A) 후처리 단계별 데이터 만들기: data/processed/<이름>_<버전>.npy
# ------------------------------------------------------------
STEPS = {
    "postA": "A 다리 뒤바뀜·튀는 값만",
    "postD": "D 믿을 수 없는 다리 채우기만",
    "postB": "B 스무딩만",
    "postC": "C 뼈 길이 고정만",
    "postABCD": "A·D·B·C 모두 (높이 보정 없음)",
}


def make_version(name, steps, p13):
    """f1_prepare_data.refine 과 같은 순서(A → D → B → C)에서 필요한 단계만 실행 (높이 보정은 하지 않음)"""
    raw = np.load(f.PROCESSED / f"{name}_raw.npy")
    vis, off = p13.load_reliability(name, len(raw))
    low = vis < p13.VIS_THRESHOLD
    bad = low | off if off is not None else low
    good = ~bad
    for pair in p13.BONE_PAIRS:
        if not any((good[:, a] & good[:, b]).sum() >= 30 or good[:, [a, b]].mean() >= 0.5 for a, b in pair):
            for a, b in pair:
                good[:, [a, b]] = True
    seq = raw
    if "A" in steps:
        seq, _ = p13.fix_leg_swaps(seq)
        seq, _ = p13.remove_spikes(seq)
    lengths = p13.reference_bone_lengths(seq, good)
    if "D" in steps:
        seq, _, _ = p13.fill_unreliable(seq, bad, method="donor", vis_ok=~low)
    if "B" in steps:
        seq = p13.smooth_by_visibility(seq, vis)[0]
    if "C" in steps:
        seq = p13.fix_bone_lengths(seq, lengths)
    return seq


def postprocess_ablation():
    p13 = importlib.import_module("p1_3_extra_post_processing")
    for name in f.list_names():
        for ver in STEPS:
            np.save(f.PROCESSED / f"{name}_{ver}.npy", make_version(name, ver[4:], p13))
    exps = {"후처리 없음 (최종)": f.FINAL,
            **{f"최종 + {t}": {**f.FINAL, "version": v} for v, t in STEPS.items()},
            "최종 + 높이 보정만 (p1_2)": {**f.FINAL, "version": "target"},
            "최종 + 전체 후처리": {**f.FINAL, "version": "refined"}}
    _, table, _ = f.run(exps, "_tmp")
    table.to_csv(OUT / "extra_postprocess.csv", index=False, encoding="utf-8-sig")
    for p in OUT.glob("experiments_tmp*.csv"):
        p.unlink()


# ------------------------------------------------------------
# B) 입력을 일부러 바꿔 보기
# ------------------------------------------------------------
LOWER_LEG = [25, 26, 27, 28, 29, 30, 31, 32]           # 무릎 ~ 발끝


def tilt(m, deg):
    """가로축 기준 회전. 음수 = 위에서 내려다본 것, 양수 = 아래에서 올려다본 것과 같음"""
    r = np.deg2rad(deg)
    x, y, z = m[..., 0], m[..., 1], m[..., 2]
    return np.stack([x, np.cos(r) * y - np.sin(r) * z, np.sin(r) * y + np.cos(r) * z], axis=-1)


def speed(m, s):
    """s=2 이면 두 배 빠른 동작. 길이가 조각보다 짧아지면 마지막 자세로 채움"""
    t = np.arange(0, len(m) - 1 + 1e-9, s)
    i = np.minimum(t.astype(int), len(m) - 2)
    a = (t - i)[:, None, None]
    return (m[i] * (1 - a) + m[i + 1] * a).astype(m.dtype)


def leg_error(m, cm, rng):
    """무릎 아래 관절을 조각 전체에서 같은 방향으로 cm 만큼 잘못 추정한 상황 (가려진 다리)"""
    d = rng.normal(size=(1, len(LOWER_LEG), 3))
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    out = m.copy()
    out[:, LOWER_LEG] += d * cm / 100
    return out


CONDITIONS = ([("보는 방향 회전(도)", v) for v in range(0, 360, 45)] +
              [("카메라 위아래 기울기(도)", v) for v in (-45, -30, -15, 0, 15, 30, 45)] +
              [("동작 속도(배)", v) for v in (0.5, 0.75, 1, 1.5, 2)] +
              [("다리 좌표 오차(cm)", v) for v in (0, 5, 10, 20, 30)])


def changed_windows(name, cfg, kind, value, rng):
    m, L = np.load(f.PROCESSED / f"{name}_{cfg['version']}.npy"), cfg["seq"]
    if kind.startswith("보는"):
        m = f.rotate_y(m, np.deg2rad(value))
    if kind.startswith("카메라"):
        m = tilt(m, value)
    if kind.startswith("동작"):
        m = speed(m, value)
        if len(m) < L:
            m = np.concatenate([m, np.repeat(m[-1:], L - len(m), axis=0)])
    ws = [m[s:s + L] for s in range(0, len(m) - L + 1, 15)]
    if kind.startswith("다리"):
        ws = [leg_error(w, value, rng) for w in ws]
    return np.asarray([f.to_feature(w, cfg["feature"]) for w in ws], np.float32)


def robustness_fold(job):
    import torch
    label, cfg, held, seed = job
    Xtr, ytr, _ = f.make_set([n for n in f.list_names() if f.source_of(n) != held], cfg, True, np.random.default_rng(seed))
    _, _, model = f.train_predict(Xtr, ytr, Xtr[:1], cfg, seed)
    rows = []
    for kind, value in CONDITIONS:
        rng = np.random.default_rng(seed)
        for name in [n for n in f.list_names() if f.source_of(n) == held]:
            with torch.no_grad():
                pred = model(torch.from_numpy(changed_windows(name, cfg, kind, value, rng))).argmax(1).numpy()
            rows += [dict(모델=label, 시드=seed, 원본=held, 조건=kind, 값=value, 정답=held.rsplit("_", 1)[0], 예측=f.CLASSES[p]) for p in pred]
    return rows


def robustness():
    models = {"베이스라인": f.BASE, "최종": {**f.BASE, **f.FINAL}}
    sources = sorted({f.source_of(n) for n in f.list_names()})
    jobs = [(k, c, h, s) for k, c in models.items() for h in sources for s in f.SEEDS]
    with Pool(f.WORKERS) as pool:
        d = pd.DataFrame([r for rs in pool.imap(robustness_fold, jobs) for r in rs])
    d["맞음"] = d["정답"] == d["예측"]
    per_seed = d.groupby(["조건", "값", "모델", "시드"], sort=False)["맞음"].mean().reset_index()
    t = per_seed.groupby(["조건", "값", "모델"], sort=False)["맞음"].agg(["mean", "std"]).reset_index()
    cls = d.groupby(["조건", "값", "모델", "정답"], sort=False)["맞음"].mean().unstack().reset_index()
    t = t.merge(cls, on=["조건", "값", "모델"]).rename(columns={"mean": "조각 정확도", "std": "±"})
    t.round(3).to_csv(OUT / "extra_robustness.csv", index=False, encoding="utf-8-sig")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    robustness()
    postprocess_ablation()
