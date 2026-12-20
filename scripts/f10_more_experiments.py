"""
[기말 10단계] 서술형 평가 이후 추가 실험: 새 영상으로 다시 재고, 학습 영상을 늘림  (▶ Run)

실험 6  진단: 테스트 영상이 클래스마다 1개(모두 3개)뿐이라 0.901 을 믿기 어렵다
        바꾼 것: 모델과 학습 데이터(12개)는 그대로 두고 테스트 영상만 3개 → 18개 (기존 3 + 새 15)
실험 7  진단: 실험 6 에서 새 영상의 정확도가 떨어졌다. 학습 영상이 클래스마다 4개라 사람·각도·도구의 종류가 부족하다
        바꾼 것: 설정은 그대로 두고 학습 영상만 12개 → 26개 (기존 12 + 새 14)
실험 8  진단: 손을 가슴 앞에 모은 런지(lunge_11, lunge_08)를 스쿼트 클린으로 틀린다. 손 높이만 보고 답하는 것 같다
        바꾼 것: 입력에서 팔(팔꿈치~손, 관절 13~22번)을 뺌
실험 9  진단: 스쿼트 클린의 시작처럼 2초만 봐서는 데드리프트와 구분할 수 없는 조각이 남는다
        바꾼 것: 모델은 그대로 두고, 조각의 확률을 앞뒤 조각과 평균한 뒤 답을 정함 (NEIGHBORS)
        실험 8, 9 는 학습 영상 26개의 교차검증으로 먼저 판단하고, 테스트 영상 18개로 확인했다.
        실험 8 은 교차검증(0.819 → 0.868)과 테스트(0.933 → 0.884)의 방향이 반대여서 채택하지 않았다.
        실험 9 는 둘 다 올라서(교차검증 0.819 → 0.843, 테스트 0.933 → 0.961) 앞뒤 2개 조각까지 평균하는 방법을 채택했다.
추가 확인
  - 학습 영상을 12 → 18 → 26개로 늘리며 같은 테스트 영상 18개로 측정. 18개에서 떨어진 이유를 찾기 위해
    먼저 넣은 6개를 하나씩만 넣거나 하나씩 빼고 다시 학습 (more_add_one.csv)
  - 데이터가 늘어난 뒤에도 이전에 고른 설정이 필요한지, 학습 영상 26개의 영상 단위 교차검증으로 다시 확인
  - 정면 맞춤을 뺀 모델이 학습 데이터에 없는 방향에서도 맞히는지: 테스트 영상의 좌표를 세로축으로 돌려서 예측 (more_rotation.csv)
  - 런지 테스트 영상이 좋아진 것이 어느 학습 영상 덕분인지: 추가한 런지 학습 영상 5개를 하나씩 빼고 다시 학습 (more_remove_one.csv)

공정한 비교: 학습 조건(Adam 0.001, 배치 16, 30 epoch, 시드 0·1·2)은 f3 과 같다. 학습·예측 함수도 f3 의 것을 그대로 쓴다.
결과: results/more_test.csv, more_test_clips.csv, more_test_videos.csv, more_cv.csv, more_cv_clips.csv, more_cv_videos.csv,
      more_add_one.csv, more_neighbors.csv, more_rotation.csv, more_remove_one.csv, checkpoints/final26_mlp.pth (학습 영상 26개로 학습한 모델, 시드 0)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import f1_prepare_data as f1
import f3_experiments as f
import f9_add_videos as f9

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
WORKERS = 8

OLD_TRAIN = sorted(s for s in f1.SOURCES if s not in f.TEST_SOURCES)          # 기존 학습 영상 12개
OLD_TEST = sorted(f.TEST_SOURCES)                                              # 기존 테스트 영상 3개
ADD_FIRST = [s for s in f9.NEW_TRAIN if int(s.rsplit("_", 1)[1]) <= 9]         # 먼저 넣는 6개 (07, 09번)
TRAIN_SETS = {12: OLD_TRAIN, 18: OLD_TRAIN + ADD_FIRST, 26: OLD_TRAIN + f9.NEW_TRAIN}
TEST = OLD_TEST + f9.NEW_TEST                                                  # 테스트 영상 18개

# 같은 테스트 영상 18개로 비교할 모델: 이름 → (베이스라인에서 바꾼 것, 학습 영상 수)
TEST_MODELS = {
    "베이스라인 설정, 학습 12개": ({}, 12),
    "최종 설정, 학습 12개": (f.FINAL, 12),          # 실험 6: 서술형 평가 때의 최종 모델을 새 테스트 영상으로 다시 측정
    "최종 설정, 학습 18개": (f.FINAL, 18),
    "최종 설정, 학습 26개": (f.FINAL, 26),          # 실험 7
    "베이스라인 설정, 학습 26개": ({}, 26),          # 데이터만 늘리고 입력은 고치지 않으면 어떻게 되는지
    # 아래는 확인용: 교차검증에서 본 것이 테스트 영상에서도 같은지 (설정을 고르는 데는 쓰지 않는다)
    "정면 맞춤을 뺌, 학습 26개": ({**f.FINAL, "feature": "pos"}, 26),
    "좌우 반전을 뺌, 학습 26개": ({**f.FINAL, "aug": "none"}, 26),
    "2초를 1초로, 학습 26개": ({**f.FINAL, "seq": 30}, 26),
    "전체 후처리를 넣음, 학습 26개": ({**f.FINAL, "version": "refined"}, 26),
    "MLP를 LSTM으로, 학습 26개": ({**f.FINAL, "model": "lstm"}, 26),
    "팔을 뺌, 학습 26개": ({**f.FINAL, "feature": "align_no_arm"}, 26),
}
# 학습 영상 26개의 교차검증: 데이터가 늘어난 뒤에도 이전 선택이 맞는지 한 가지씩 되돌려 확인
CV_EXPERIMENTS = {
    "최종 설정": f.FINAL,
    "정면 맞춤을 뺌": {**f.FINAL, "feature": "pos"},
    "좌우 반전을 뺌": {**f.FINAL, "aug": "none"},
    "2초를 1초로": {**f.FINAL, "seq": 30},
    "전체 후처리를 넣음": {**f.FINAL, "version": "refined"},
    "MLP를 LSTM으로": {**f.FINAL, "model": "lstm"},
}
# 실험 8: 교차검증으로 비교
EXTRA = {"팔(팔꿈치~손)을 뺌": {**f.FINAL, "feature": "align_no_arm"}}
NEIGHBORS = [0, 1, 2]     # 실험 9: 앞뒤로 몇 개의 조각까지 함께 평균할지 (0 = 지금 방법)
FINAL_NEIGHBORS = 2       # 실험 9 에서 고른 값. 데모(f7)와 유니티 시각화(f12)의 예측에 사용
ANGLES = [0, 45, 90, 135, 180, 225, 270, 315]      # 테스트 영상의 사람을 세로축으로 돌리는 각도


SAVE_MODEL = "최종 설정, 학습 26개"


def clip_names(sources):
    """원본 영상 이름들 → 그 영상에서 자른 구간 이름들. 기존 영상은 f3/f4 와 같은 순서로 둔다 (같은 결과가 나오게)"""
    sources = set(sources)
    old = [n for n in f.list_names(trim=True) + f.list_names(trim=True, test=True) if f.source_of(n) in sources]
    new = [n for n in f9.NEW_CLIPS if f1.source_of(n) in sources and (f.PROCESSED / f"{n}_raw.npy").exists()]
    return old + new


def run_job(job):
    label, chg, train_src, test_src, seed = job
    assert not set(train_src) & set(test_src), "학습 영상과 평가 영상이 겹치면 안 됩니다"
    cfg = {**f.BASE, **chg}
    rng = np.random.default_rng(seed)
    Xtr, ytr, _ = f.make_set(clip_names(train_src), cfg, True, rng)
    Xte, yte, meta = f.make_set(clip_names(test_src), cfg, False, rng)
    prob, tr_acc, model = f.train_predict(Xtr, ytr, Xte, cfg, seed)
    if label == SAVE_MODEL and seed == 0:           # 데모(f7), 유니티 시각화(f12), 직접 찍은 영상 예측(f8)에서 사용
        import torch
        torch.save({"state_dict": model.state_dict(), "config": cfg, "classes": f.CLASSES}, ROOT / "checkpoints" / "final26_mlp.pth")
    return [dict(실험=label, 시드=seed, 원본=src, 파일=file, 조각=i, 정답=f.CLASSES[t], 예측=f.CLASSES[int(p.argmax())],
                 학습정확도=tr_acc, 학습조각=len(Xtr), **{c: float(v) for c, v in zip(f.CLASSES, p)})
            for (src, file, i), t, p in zip(meta, yte, prob)]


def video_table(clips):
    """영상별: 조각 정확도, 예측 비율, 영상의 답을 맞힌 시드 수, 영상 정보"""
    info = {}
    for n, (s, e, view, tool, why) in f9.NEW_CLIPS.items():
        d = info.setdefault(f1.source_of(n), {"보는 방향": [], "도구": tool})
        d["보는 방향"].append(view)
    rows = []
    for (exp, src), s in clips.groupby(["실험", "원본"], sort=False):
        truth = s["정답"].iloc[0]
        v = s.groupby("시드")[f.CLASSES].mean()
        d = info.get(src, {})
        rows.append({"실험": exp, "원본": src, "정답": truth, "새 영상": src in f9.NEW_SOURCES,
                     "조각 수": int(len(s) / s["시드"].nunique()), "조각 정확도": (s["정답"] == s["예측"]).mean(),
                     **{f"→{c}": (s["예측"] == c).mean() for c in f.CLASSES},
                     "영상을 맞힌 시드 수": int((v.idxmax(axis=1) == truth).sum()),
                     "보는 방향": " / ".join(dict.fromkeys(d.get("보는 방향", []))), "도구": d.get("도구", "")})
    return pd.DataFrame(rows).round(3)


def summary(clips):
    table, _ = f.summarize(clips)
    extra = []
    for exp, g in clips.groupby("실험", sort=False):
        new = g[g["원본"].isin(f9.NEW_SOURCES)]
        old = g[~g["원본"].isin(f9.NEW_SOURCES)]
        extra.append({"기존 영상 조각 정확도": (old["정답"] == old["예측"]).mean() if len(old) else np.nan,
                      "새 영상 조각 정확도": (new["정답"] == new["예측"]).mean() if len(new) else np.nan,
                      "조각 수": int(len(g) / g["시드"].nunique())})
    return pd.concat([table, pd.DataFrame(extra).round(3)], axis=1)


def show(clips, title):
    for exp, g in clips.groupby("실험", sort=False):
        print(f"\n[{title}: {exp}] 조각 혼동 행렬 (시드 3개 합계, 행=정답)")
        print(pd.crosstab(g["정답"], g["예측"]).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_string())


def average_neighbors(prob, k=FINAL_NEIGHBORS):
    """(조각 수, 3) 확률을 앞뒤 k개 조각과 평균. 조각은 0.5초씩 겹쳐 있으므로 k=2 이면 앞뒤 1초씩, 모두 4초를 보는 셈이다"""
    return np.stack([prob[max(0, i - k):i + k + 1].mean(0) for i in range(len(prob))])


def neighbors(clips, k):
    """조각의 확률을 같은 구간의 앞뒤 k개 조각과 평균한 뒤 다시 정한 예측 (모델은 그대로)"""
    out = clips.sort_values(["실험", "시드", "파일", "조각"]).copy()
    for _, idx in out.groupby(["실험", "시드", "파일"], sort=False).groups.items():
        out.loc[idx, f.CLASSES] = average_neighbors(out.loc[idx, f.CLASSES].to_numpy(), k)
    out["예측"] = np.array(f.CLASSES)[out[f.CLASSES].to_numpy().argmax(1)]
    return out


def neighbor_table(cv, test):
    rows = []
    for data, clips in (("교차검증 (학습 영상 26개)", cv[cv["실험"] == "최종 설정"]), ("테스트 영상 18개", test[test["실험"] == SAVE_MODEL])):
        for k in NEIGHBORS:
            s = neighbors(clips, k)
            acc = (s["정답"] == s["예측"]).groupby(s["시드"]).mean()
            pair = lambda a, b: int(((s["정답"] == a) & (s["예측"] == b)).sum())
            v = s.groupby(["시드", "원본"])[f.CLASSES].mean()
            right = (v.idxmax(axis=1) == [f1.class_of(x) for x in v.index.get_level_values(1)]).groupby(level=0).sum()
            rows.append({"데이터": data, "앞뒤 조각 수": k, "맞힌 영상 수(평균)": right.mean(), "전체 영상": s["원본"].nunique(), "함께 보는 시간(초)": 2 + k, "조각 정확도": acc.mean(), "±": acc.std(ddof=0),
                         "스쿼트 클린→데드리프트": pair("squat_clean", "deadlift"), "데드리프트→스쿼트 클린": pair("deadlift", "squat_clean"),
                         "런지→데드리프트": pair("lunge", "deadlift"), "런지→스쿼트 클린": pair("lunge", "squat_clean"),
                         "틀린 조각": int((s["정답"] != s["예측"]).sum()), "조각 수": len(s)})
    return pd.DataFrame(rows).round(3)


def add_one(pool):
    """학습 18개에서 떨어진 이유 찾기: 먼저 넣은 6개를 하나씩만 넣거나, 6개 중 하나만 빼고 학습해 같은 테스트 영상으로 측정"""
    base = TRAIN_SETS[12]
    jobs = [(f"12개 + {x}", f.FINAL, base + [x], TEST, seed) for x in ADD_FIRST for seed in f.SEEDS]
    jobs += [(f"18개에서 {x} 뺌", f.FINAL, base + [y for y in ADD_FIRST if y != x], TEST, seed) for x in ADD_FIRST for seed in f.SEEDS]
    c = pd.DataFrame([r for rs in pool.imap(run_job, jobs) for r in rs])
    rows = []
    for exp, g in c.groupby("실험", sort=False):
        ok = g["정답"] == g["예측"]
        pair = lambda a, b: int(((g["정답"] == a) & (g["예측"] == b)).sum())
        rows.append({"실험": exp, "조각 정확도": ok.mean(), "lunge_10": ok[g["원본"] == "lunge_10"].mean(), "deadlift_05": ok[g["원본"] == "deadlift_05"].mean(),
                     "런지→데드리프트": pair("lunge", "deadlift"), "데드리프트→런지": pair("deadlift", "lunge"),
                     "스쿼트 클린→데드리프트": pair("squat_clean", "deadlift")})
    return pd.DataFrame(rows).round(3)


def remove_one(pool):
    """학습 26개에서 추가한 런지 영상을 하나씩 빼고 학습 → 런지 테스트 영상이 어느 학습 영상에 기대고 있는지 확인"""
    full = TRAIN_SETS[26]
    lunges = [s for s in f9.NEW_TRAIN if s.startswith("lunge")]
    jobs = [("26개 (빼지 않음)", f.FINAL, full, TEST, seed) for seed in f.SEEDS]
    jobs += [(f"{x} 뺌", f.FINAL, [s for s in full if s != x], TEST, seed) for x in lunges for seed in f.SEEDS]
    c = pd.DataFrame([r for rs in pool.imap(run_job, jobs) for r in rs])
    rows = []
    for exp, g in c.groupby("실험", sort=False):
        ok = g["정답"] == g["예측"]
        pair = lambda a, b: int(((g["정답"] == a) & (g["예측"] == b)).sum())
        rows.append({"실험": exp, "조각 정확도": ok.mean(), **{v: ok[g["원본"] == v].mean() for v in ("lunge_08", "lunge_10", "lunge_12")},
                     "런지→데드리프트": pair("lunge", "deadlift"), "런지→스쿼트 클린": pair("lunge", "squat_clean")})
    return pd.DataFrame(rows).round(3)


def rotation_job(job):
    """학습 영상 26개로 학습하고, 테스트 영상의 사람을 여러 각도로 돌려서 예측 (동작은 같고 보는 방향만 달라진다)"""
    label, chg, seed = job
    cfg = {**f.BASE, **chg}
    Xtr, ytr, _ = f.make_set(clip_names(TRAIN_SETS[26]), cfg, True, np.random.default_rng(seed))
    wins, y = [], []
    for n in clip_names(TEST):
        for w in f.windows(n, cfg):
            wins.append(w); y.append(f.CLASSES.index(f1.class_of(n)))
    Xte = np.asarray([f.to_feature(f.rotate_y(w, np.deg2rad(a)), cfg["feature"]) for a in ANGLES for w in wins], np.float32)
    prob, _, _ = f.train_predict(Xtr, ytr, Xte, cfg, seed)
    ok = prob.argmax(1).reshape(len(ANGLES), -1) == np.asarray(y)
    return [{"실험": label, "시드": seed, "각도": a, "조각 정확도": ok[k].mean(),
             **{f"{c} 정확도": ok[k][np.asarray(y) == i].mean() for i, c in enumerate(f.CLASSES)}} for k, a in enumerate(ANGLES)]


def rotation_table(pool):
    jobs = [(label, chg, seed) for label, chg in (("최종 설정", f.FINAL), ("정면 맞춤을 뺌", {**f.FINAL, "feature": "pos"})) for seed in f.SEEDS]
    t = pd.DataFrame([r for rs in pool.imap(rotation_job, jobs) for r in rs])
    g = t.groupby(["실험", "각도"], sort=False)
    out = g.mean(numeric_only=True).drop(columns="시드")
    out.insert(1, "±", g["조각 정확도"].std(ddof=0))
    return out.reset_index().round(3)


def same_as_before(clips):
    """학습 12개 + 최종 설정으로 기존 테스트 영상 3개를 예측한 결과가 f4 의 결과(final_test_clips.csv)와 같은지 확인"""
    path = OUT / "final_test_clips.csv"
    if not path.exists():
        return None
    a = pd.read_csv(path, encoding="utf-8-sig")
    a = a[a["모델"] == "최종"].sort_values(["시드", "파일", "조각"])["예측"].tolist()
    b = clips[(clips["실험"] == "최종 설정, 학습 12개") & clips["원본"].isin(OLD_TEST)]
    return a == b.sort_values(["시드", "파일", "조각"])["예측"].tolist()


def main():
    missing = [n for n in f9.NEW_CLIPS if not (f.PROCESSED / f"{n}_raw.npy").exists()]
    if missing:
        print("⚠ 좌표가 없는 구간(먼저 f9_add_videos.py 를 실행):", missing)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    OUT.mkdir(exist_ok=True)

    # 1) 같은 테스트 영상 18개로 비교 (실험 6, 7)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    models = dict(TEST_MODELS)
    jobs = [(label, chg, TRAIN_SETS[k], TEST, seed) for label, (chg, k) in models.items() for seed in f.SEEDS]
    print(f"테스트 영상 {len(TEST)}개, 학습 영상 {[len(v) for v in TRAIN_SETS.values()]}개, 학습 {len(jobs)}번 실행")
    with Pool(WORKERS) as pool:
        test = pd.DataFrame([r for rs in pool.imap(run_job, jobs) for r in rs])
    test.round(4).to_csv(OUT / "more_test_clips.csv", index=False, encoding="utf-8-sig")
    table = summary(test)
    table.to_csv(OUT / "more_test.csv", index=False, encoding="utf-8-sig")
    video_table(test).to_csv(OUT / "more_test_videos.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    show(test[test["실험"].isin(list(TEST_MODELS)[:5])], "테스트 18개")
    print("\n기존 테스트 영상 3개의 예측이 f4 의 결과와 같은가:", {True: "예", False: "아니오", None: "비교할 파일 없음"}[same_as_before(test)])
    with Pool(WORKERS) as pool:
        one = add_one(pool)
    one.to_csv(OUT / "more_add_one.csv", index=False, encoding="utf-8-sig")
    print("\n[먼저 넣은 6개를 하나씩 넣거나 뺀 결과]")
    print(one.to_string(index=False))

    # 2) 학습 영상 26개의 영상 단위 교차검증 (이전 선택을 다시 확인 + 실험 8 후보)
    #    같은 채널의 영상(같은 사람, 같은 장소일 수 있음)은 함께 뺀다: squat_clean_03 과 13, deadlift_02 와 squat_clean_09
    sources = TRAIN_SETS[26]
    groups = {}
    for s in sources:
        groups.setdefault(f9.channel_of(s), []).append(s)
    experiments = {**CV_EXPERIMENTS, **EXTRA}
    jobs = [(label, chg, [s for s in sources if s not in held], held, seed)
            for label, chg in experiments.items() for held in groups.values() for seed in f.SEEDS]
    print(f"\n교차검증: 학습 영상 {len(sources)}개를 채널 {len(groups)}개로 묶음, 학습 {len(jobs)}번 실행")
    with Pool(WORKERS) as pool:
        cv = pd.DataFrame([r for rs in pool.imap(run_job, jobs, chunksize=2) for r in rs])
    cv.round(4).to_csv(OUT / "more_cv_clips.csv", index=False, encoding="utf-8-sig")
    table = summary(cv)
    table.to_csv(OUT / "more_cv.csv", index=False, encoding="utf-8-sig")
    video_table(cv).to_csv(OUT / "more_cv_videos.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    show(cv[cv["실험"].isin(["최종 설정", *EXTRA])], "교차검증 26개")

    # 3) 실험 9: 앞뒤 조각과 평균 (저장된 확률로 계산하므로 다시 학습하지 않는다)
    nb = neighbor_table(cv, test)
    nb.to_csv(OUT / "more_neighbors.csv", index=False, encoding="utf-8-sig")
    print("\n[앞뒤 조각과 평균]")
    print(nb.to_string(index=False))

    # 4) 정면 맞춤이 아직 필요한지: 사람을 돌린 테스트 영상으로 확인
    with Pool(WORKERS) as pool:
        rot = rotation_table(pool)
    rot.to_csv(OUT / "more_rotation.csv", index=False, encoding="utf-8-sig")
    print("\n[테스트 영상의 사람을 돌렸을 때]")
    print(rot.to_string(index=False))

    # 5) 추가한 런지 학습 영상을 하나씩 뺐을 때
    with Pool(WORKERS) as pool:
        rem = remove_one(pool)
    rem.to_csv(OUT / "more_remove_one.csv", index=False, encoding="utf-8-sig")
    print("\n[추가한 런지 학습 영상을 하나씩 뺐을 때, 테스트 18개]")
    print(rem.to_string(index=False))


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
