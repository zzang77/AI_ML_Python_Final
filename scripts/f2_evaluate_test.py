"""
[기말 2단계] 학습에 쓰지 않은 테스트 영상 전체를 한 번에 평가  (▶ Run)
  p4_predict.py 와 같은 방식(1초 조각마다 확률 → 평균)으로 data/test_keypoints/<클래스>/ 의 모든 파일을 예측한다.
  결과: results/test_clips.csv (조각별), results/test_videos.csv (영상별)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP
from p2_create_dataset import create_sequences, load_raw_keypoints

TEST_DIR = ROOT / "data" / "test_keypoints"
OUT_DIR = ROOT / "results"


def main():
    labels = json.load(open(ROOT / "data" / "dataset" / "labels.json", encoding="utf-8"))
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = ActionMLP(num_classes=len(names))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / "best_mlp.pth", map_location="cpu", weights_only=True))
    model.eval()

    rows = []
    for cls in names:
        for path in sorted((TEST_DIR / cls).glob("*.npy")):
            X = torch.from_numpy(np.asarray(create_sequences(load_raw_keypoints(path)), dtype=np.float32))
            with torch.no_grad():
                prob = torch.softmax(model(X), dim=1).numpy()
            for i, p in enumerate(prob):
                rows.append({"원본": re.sub(r"(_\d+)[a-z]$", r"\1", path.stem), "파일": path.stem, "정답": cls,
                             "조각": i, "시작(초)": i * 15 / 30, **{n: float(v) for n, v in zip(names, p)},
                             "예측": names[int(p.argmax())]})
    clips = pd.DataFrame(rows)
    OUT_DIR.mkdir(exist_ok=True)
    clips.round(4).to_csv(OUT_DIR / "test_clips.csv", index=False, encoding="utf-8-sig")
    videos = clips.groupby(["정답", "원본"])[names].mean()
    videos["예측"] = videos[names].idxmax(axis=1)
    videos["조각 정확도"] = clips.assign(ok=clips["정답"] == clips["예측"]).groupby(["정답", "원본"])["ok"].mean()
    videos.round(4).to_csv(OUT_DIR / "test_videos.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(videos.round(3).to_string())
    print("\n조각 단위 혼동 행렬 (행 = 정답, 열 = 예측)")
    print(pd.crosstab(clips["정답"], clips["예측"]).reindex(index=names, columns=names, fill_value=0).to_string())
    ok = (clips["정답"] == clips["예측"]).mean()
    vok = (videos.index.get_level_values(0) == videos["예측"]).mean()
    print(f"\n조각 정확도 {ok:.3f} ({(clips['정답'] == clips['예측']).sum()}/{len(clips)}),  영상 정확도 {vok:.3f}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding="utf-8", errors="replace")
    main()
