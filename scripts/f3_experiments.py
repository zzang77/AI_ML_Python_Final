"""
[기말 3단계] 비교 실험  (▶ Run)

평가 방법: 학습용 원본 영상 중 1개를 빼고 나머지로 학습 → 뺀 영상을 맞히는지 확인. 이것을 영상 수만큼 반복.
          (검증 영상이 클래스당 1개뿐이면 어떤 영상이 걸리느냐에 따라 점수가 크게 달라지므로)
          시드 3개로 반복해 평균 ± 표준편차를 기록. 테스트 영상(05번)은 여기서 절대 쓰지 않는다.
공정한 비교: 한 번에 하나만 바꾸고, 학습 조건(Adam 0.001, 배치 16, 30 epoch)은 모두 같게 한다.
          점수를 보고 epoch 를 고르지 않고 항상 마지막 epoch 모델을 쓴다.
결과: results/experiments.csv, results/experiments_by_video.csv, results/experiments_clips.csv
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PROCESSED = ROOT / "data" / "processed"
TEST_SOURCES = {"squat_clean_05", "lunge_05", "deadlift_05"}
CLASSES = ["deadlift", "lunge", "squat_clean"]
SEEDS = [0, 1, 2]
EPOCHS, BATCH, LR = 30, 16, 0.001
WORKERS = 8                # 메모리가 부족하면 멈출 수 있으므로 작게 설정

BASE = dict(version="refined", seq=30, model="mlp", feature="pos", aug="none", trim=True)
EXPERIMENTS = {
    # 1차: 베이스라인에서 하나씩만 바꿈
    "0. 베이스라인 (후처리 O, 1초, 위치, MLP)": {},
    "1. 후처리 없음 (원본)": dict(version="raw"),
    "2. 높이 보정만 (p1_2)": dict(version="target"),
    "3. 영상을 자르지 않고 통째로 학습": dict(trim=False),
    "4. 조각 길이 2초 (60프레임)": dict(seq=60),
    "5. LSTM": dict(model="lstm"),
    "6. 팔(팔꿈치~손) 제외": dict(feature="no_arm"),
    "7. 좌우 반전으로 데이터 2배": dict(aug="mirror"),
    "8. 카메라 각도 무작위 회전 증강": dict(aug="rotate"),
    "9. 관절 각도 8개만": dict(feature="angle"),
    "10. 몸 방향을 정면으로 맞춤": dict(feature="align"),
    # 2차: 가장 좋았던 10번을 새 기준으로 놓고 다시 하나씩 바꿈
    "10-1. 정면 맞춤 + 후처리 없음": dict(feature="align", version="raw"),
    "10-2. 정면 맞춤 + 통째로 학습": dict(feature="align", trim=False),
    "10-3. 정면 맞춤 + 2초": dict(feature="align", seq=60),
    "10-4. 정면 맞춤 + LSTM": dict(feature="align", model="lstm"),
    "10-5. 정면 맞춤 + LSTM + 2초": dict(feature="align", model="lstm", seq=60),
    "10-6. 정면 맞춤 + 관절 각도": dict(feature="align+angle"),
    "10-7. 정면 맞춤 + 좌우 반전": dict(feature="align", aug="mirror"),
    "10-8. 정면 맞춤 + 좌우 반전 + LSTM": dict(feature="align", aug="mirror", model="lstm"),
    "10-9. 정면 맞춤 + 좌우 반전 + 2초": dict(feature="align", aug="mirror", seq=60),
    "10-10. 정면 맞춤 + 좌우 반전 + 2초 + LSTM": dict(feature="align", aug="mirror", seq=60, model="lstm"),
    "10-11. 정면 맞춤 + 좌우 반전 + 2초 + 후처리 없음": dict(feature="align", aug="mirror", seq=60, version="raw"),
}
# 3차: 교차검증에서 가장 좋았던 10-11 을 최종 설정으로 정하고, 한 가지씩 바꿔서 각 요소가 정말 필요한지 확인
FINAL = dict(feature="align", aug="mirror", seq=60, version="raw")
FINAL_EXPERIMENTS = {
    "최종": FINAL,
    "최종에서 정면 맞춤을 뺌": {**FINAL, "feature": "pos"},
    "최종에서 좌우 반전을 뺌": {**FINAL, "aug": "none"},
    "최종에서 2초를 1초로": {**FINAL, "seq": 30},
    "최종에서 영상 자르기를 뺌": {**FINAL, "trim": False},
    "최종에서 MLP를 LSTM으로": {**FINAL, "model": "lstm"},
    "최종에서 팔(팔꿈치~손)을 뺌": {**FINAL, "feature": "align_no_arm"},
    "최종에 높이 보정(p1_2)을 더함": {**FINAL, "version": "target"},
    "최종에 전체 후처리(p1_2+p1_3)를 더함": {**FINAL, "version": "refined"},
}

LEFT_RIGHT = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
              (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
PERM = list(range(33))
for _l, _r in LEFT_RIGHT:
    PERM[_l], PERM[_r] = _r, _l
# 관절 각도: (한쪽 끝, 꼭짓점, 다른 끝) = 무릎, 엉덩이, 팔꿈치, 어깨 × 왼쪽·오른쪽
ANGLES = [(23, 25, 27), (24, 26, 28), (11, 23, 25), (12, 24, 26), (11, 13, 15), (12, 14, 16), (13, 11, 23), (14, 12, 24)]


def source_of(name):
    return re.sub(r"(_\d+)[a-z]$", r"\1", name)


def joint_angles(m):
    """(T,33,3) → (T,8) 관절 각도, 0(완전히 접힘)~1(완전히 폄)"""
    out = []
    for a, b, c in ANGLES:
        u, v = m[:, a] - m[:, b], m[:, c] - m[:, b]
        cos = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-8)
        out.append(np.arccos(np.clip(cos, -1, 1)) / np.pi)
    return np.stack(out, axis=1)


def rotate_y(m, rad):
    """세로축 기준으로 몸을 돌림 = 카메라가 사람 둘레를 돈 것과 같음"""
    c, s = np.cos(rad), np.sin(rad)
    x, y, z = m[..., 0], m[..., 1], m[..., 2]
    return np.stack([c * x + s * z, y, -s * x + c * z], axis=-1)


def mirror(m):
    out = m.copy()
    out[..., 0] *= -1
    return out[:, PERM]


def to_feature(m, kind):
    """조각 (seq,33,3) → (seq, 특징 수)"""
    T = len(m)
    if kind == "pos":
        return m.reshape(T, -1)
    if kind == "angle":
        return joint_angles(m)
    if kind == "pos+angle":
        return np.concatenate([m.reshape(T, -1), joint_angles(m)], axis=1)
    if kind.startswith("align"):                       # 골반 왼쪽→오른쪽 방향이 x축과 나란해지도록 회전
        hip = (m[:, 24] - m[:, 23]).mean(0)
        r = rotate_y(m, np.arctan2(hip[2], hip[0]))
        if kind == "align_no_arm":
            return r[:, [j for j in range(33) if not 13 <= j <= 22]].reshape(T, -1)
        return r.reshape(T, -1) if kind == "align" else np.concatenate([r.reshape(T, -1), joint_angles(m)], axis=1)
    if kind == "no_arm":
        keep = [j for j in range(33) if not 13 <= j <= 22]
        return m[:, keep].reshape(T, -1)
    raise ValueError(kind)


def list_names(trim=True, test=False):
    import f1_prepare_data as f1       # 영상 목록(f1.SOURCES)에 있는 15개만 사용. 직접 찍은 영상처럼 다른 파일이 폴더에 있어도 학습·검증에 들어가지 않는다
    names = []
    for p in sorted(PROCESSED.glob("*_refined.npy")):
        n = p.name[: -len("_refined.npy")]
        full = n.startswith("full_")
        base = n[5:] if full else n
        if source_of(base) not in f1.SOURCES or source_of(base).rsplit("_", 1)[0] not in CLASSES or full == trim:
            continue
        if (source_of(base) in TEST_SOURCES) == test:
            names.append(n)
    return names


def windows(name, cfg):
    m = np.load(PROCESSED / f"{name}_{cfg['version']}.npy")
    L = cfg["seq"]
    return [m[s:s + L] for s in range(0, len(m) - L + 1, 15)]


def make_set(names, cfg, train, rng):
    X, y, meta = [], [], []
    for n in names:
        src = source_of(n.replace("full_", ""))
        for i, w in enumerate(windows(n, cfg)):
            variants = [w]
            if train and "mirror" in cfg["aug"]:
                variants.append(mirror(w))
            if train and "rotate" in cfg["aug"]:       # 조각마다 무작위 각도로 돌린 것 3개 추가
                variants += [rotate_y(v, rng.uniform(-np.pi, np.pi)) for v in list(variants) for _ in range(3)]
            for v in variants:
                X.append(to_feature(v, cfg["feature"]))
                y.append(CLASSES.index(src.rsplit("_", 1)[0]))
            meta.append((src, n, i))
    return np.asarray(X, np.float32), np.asarray(y), meta


def build_model(kind, seq, feat, n_classes):
    import torch.nn as nn
    if kind == "mlp":
        from p3_train_mlp import ActionMLP
        return ActionMLP(input_size=seq * feat, num_classes=n_classes)

    class ActionLSTM(nn.Module):
        """프레임을 순서대로 읽고 마지막 기억(hidden state)으로 분류"""
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(feat, 64, batch_first=True)
            self.fc = nn.Linear(64, n_classes)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.fc(h[-1])
    return ActionLSTM()


def train_predict(Xtr, ytr, Xte, cfg, seed):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = build_model(cfg["model"], cfg["seq"], Xtr.shape[2], len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = torch.nn.CrossEntropyLoss()
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr).long()
    for _ in range(EPOCHS):
        model.train()
        order = torch.randperm(len(X))
        for k in range(0, len(X), BATCH):
            idx = order[k:k + BATCH]
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        tr_acc = (model(X).argmax(1) == y).float().mean().item()
        return torch.softmax(model(torch.from_numpy(Xte)), 1).numpy(), tr_acc, model


def run_fold(job):
    exp, cfg, held, seed = job
    train_names = [n for n in list_names(trim=cfg["trim"]) if source_of(n.replace("full_", "")) != held]
    test_names = [n for n in list_names(trim=True) if source_of(n) == held]     # 평가는 항상 잘라낸 동작 구간으로
    rng = np.random.default_rng(seed)
    Xtr, ytr, _ = make_set(train_names, cfg, True, rng)
    Xte, yte, meta = make_set(test_names, cfg, False, rng)
    prob, tr_acc, _ = train_predict(Xtr, ytr, Xte, cfg, seed)
    return [dict(실험=exp, 시드=seed, 원본=src, 파일=f, 조각=i, 정답=CLASSES[t], 예측=CLASSES[int(p.argmax())],
                 학습정확도=tr_acc, 학습조각=len(Xtr), **{c: float(v) for c, v in zip(CLASSES, p)})
            for (src, f, i), t, p in zip(meta, yte, prob)]


def summarize(clips):
    rows, per_video = [], []
    for exp, g in clips.groupby("실험", sort=False):
        clip_acc, video_acc, bal = [], [], []
        for seed, s in g.groupby("시드"):
            ok = s["정답"] == s["예측"]
            clip_acc.append(ok.mean())
            bal.append(ok.groupby(s["정답"]).mean().mean())
            v = s.groupby(["정답", "원본"])[CLASSES].mean()
            video_acc.append((v.idxmax(axis=1) == v.index.get_level_values(0)).sum())
        acc = (g["정답"] == g["예측"]).groupby(g["정답"]).mean()
        rows.append({"실험": exp, "조각 정확도": np.mean(clip_acc), "±": np.std(clip_acc), "클래스 평균 정확도": np.mean(bal),
                     "맞힌 영상 수(평균)": np.mean(video_acc), "전체 영상": g["원본"].nunique(),
                     **{f"{c} 정확도": acc[c] for c in CLASSES}, "학습 정확도": g["학습정확도"].mean(), "학습 조각": int(g["학습조각"].mean())})
        for src, s in g.groupby("원본"):
            per_video.append({"실험": exp, "원본": src, "조각 정확도": (s["정답"] == s["예측"]).mean(),
                              **{f"→{c}": (s["예측"] == c).mean() for c in CLASSES}})
    return pd.DataFrame(rows).round(3), pd.DataFrame(per_video).round(3)


def run(experiments, tag=""):
    sources = sorted({source_of(n) for n in list_names()})
    jobs = [(exp, {**BASE, **chg}, held, seed) for exp, chg in experiments.items() for held in sources for seed in SEEDS]
    print(f"학습용 영상 {len(sources)}개, 학습 {len(jobs)}번 실행")
    with Pool(WORKERS) as pool:
        clips = pd.DataFrame([r for rs in pool.imap(run_fold, jobs, chunksize=2) for r in rs])
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    table, per_video = summarize(clips)
    clips.round(4).to_csv(out / f"experiments{tag}_clips.csv", index=False, encoding="utf-8-sig")
    table.to_csv(out / f"experiments{tag}.csv", index=False, encoding="utf-8-sig")
    per_video.to_csv(out / f"experiments{tag}_by_video.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(table.to_string(index=False))
    return clips, table, per_video


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    run(EXPERIMENTS)
    run(FINAL_EXPERIMENTS, "_final")
