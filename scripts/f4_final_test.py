"""
[기말 4단계] 최종 모델 학습 + 테스트 영상 평가  (▶ Run)
  f3 교차검증에서 고른 설정(정면 맞춤 + 좌우 반전 + 2초, 후처리 없음, MLP)으로 학습용 영상 전체를 학습하고
  학습에 쓰지 않은 테스트 영상 3개를 예측한다. 같은 조건의 베이스라인과 비교한다 (시드 3개).
결과: results/final_test.csv, results/final_test_clips.csv, checkpoints/final_mlp.pth, checkpoints/baseline_mlp.pth
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import f3_experiments as f

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
MODELS = {"베이스라인": {}, "최종": f.FINAL,
          "최종 + 전체 후처리": {**f.FINAL, "version": "refined"}}


def main():
    import torch
    rows, clips = [], []
    train_names, test_names = f.list_names(trim=True), f.list_names(trim=True, test=True)
    for label, chg in MODELS.items():
        cfg = {**f.BASE, **chg}
        for seed in f.SEEDS:
            rng = np.random.default_rng(seed)
            Xtr, ytr, _ = f.make_set(train_names, cfg, True, rng)
            Xte, yte, meta = f.make_set(test_names, cfg, False, rng)
            prob, tr_acc, model = f.train_predict(Xtr, ytr, Xte, cfg, seed)
            if seed == 0 and label in ("베이스라인", "최종"):       # p4_predict.py 와 f7_demo_video.py 에서 사용
                torch.save({"state_dict": model.state_dict(), "config": cfg, "classes": f.CLASSES},
                           ROOT / "checkpoints" / ("final_mlp.pth" if label == "최종" else "baseline_mlp.pth"))
            for (src, file, i), t, p in zip(meta, yte, prob):
                m = np.load(f.PROCESSED / f"{file}_{cfg['version']}.npy")[i * 15:i * 15 + cfg["seq"]]
                ang = f.joint_angles(m) * 180
                clips.append(dict(모델=label, 시드=seed, 원본=src, 파일=file, 조각=i, 시작초=i * 0.5, 정답=f.CLASSES[t],
                                  예측=f.CLASSES[int(p.argmax())], **{c: float(v) for c, v in zip(f.CLASSES, p)},
                                  무릎최소각=float(ang[:, :2].min()), 엉덩이최소각=float(ang[:, 2:4].min())))
            s = pd.DataFrame([c for c in clips if c["모델"] == label and c["시드"] == seed])
            v = s.groupby(["정답", "원본"])[f.CLASSES].mean()
            rows.append({"모델": label, "시드": seed, "학습 정확도": tr_acc, "조각 수": len(s),
                         "조각 정확도": (s["정답"] == s["예측"]).mean(),
                         "맞힌 영상": int((v.idxmax(axis=1) == v.index.get_level_values(0)).sum()),
                         **{f"{c} 조각": (s[s["정답"] == c]["예측"] == c).mean() for c in f.CLASSES},
                         **{f"{c} 확신도": v.loc[c, c].iloc[0] for c in f.CLASSES}})
    table, clips = pd.DataFrame(rows), pd.DataFrame(clips)
    OUT.mkdir(exist_ok=True)
    table.round(3).to_csv(OUT / "final_test.csv", index=False, encoding="utf-8-sig")
    clips.round(3).to_csv(OUT / "final_test_clips.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(table.round(3).to_string(index=False))
    print(table.groupby("모델", sort=False).mean(numeric_only=True).round(3).T.to_string())
    for label in MODELS:
        s = clips[clips["모델"] == label]
        print(f"\n[{label}] 조각 혼동 행렬 (시드 3개 합계, 행=정답)")
        print(pd.crosstab(s["정답"], s["예측"]).reindex(index=f.CLASSES, columns=f.CLASSES, fill_value=0).to_string())
        wrong = s[(s["정답"] != s["예측"])].groupby(["파일", "시작초", "예측"]).agg(틀린시드=("시드", "count"), 무릎=("무릎최소각", "first"), 엉덩이=("엉덩이최소각", "first"))
        print(wrong.round(0).to_string())


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
