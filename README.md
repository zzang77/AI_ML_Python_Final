# 3D 관절 좌표로 운동 동작 구분하기: 데드리프트, 런지, 스쿼트 클린

인공지능과 머신러닝 기말 프로젝트 (Video-based Human Action Recognition)

운동 영상에서 MediaPipe로 관절 33개의 3D 좌표를 추출하고, 2초 길이의 움직임을 MLP로 분류한다.
제공된 기본 코드(p1~p4)에서 시작해 입력을 개선했고, 서술형 평가 이후에 영상을 더 모아 다시 확인한 뒤 직접 찍은 영상으로 평가했다.

| | 교차검증 (학습용 영상 12개) | 테스트 영상 3개 | 유튜브 테스트 영상 18개 | 직접 찍은 테스트 영상 6개 |
|---|---|---|---|---|
| 베이스라인 (학습 12개) | 0.480 ± 0.013, 7 / 12 | 0.672, 2 / 3 | 0.537 ± 0.013, 11.7 / 18 | 0.733 ± 0.005, 6 / 6 |
| 평가 때의 최종 모델 (학습 12개) | **0.969 ± 0.005, 12 / 12** | **0.901, 3 / 3** | 0.859 ± 0.005, 17 / 18 | 0.784 ± 0.000, 5 / 6 |
| 평가 이후: 학습 영상 26개 | | | 0.933 ± 0.017, 18 / 18 | 0.724 |
| 평가 이후: 학습 영상 26개 + 앞뒤 조각 평균 (최종 모델) | | | **0.961 ± 0.023, 18 / 18** | 0.721 ± 0.009, 4.7 / 6 |

값은 조각 정확도와 맞힌 영상 수이고, 모두 시드 0, 1, 2로 세 번 학습한 평균이다.
유튜브 테스트 영상 18개는 평가 때의 3개에 평가 이후 추가한 15개를 더한 것이다. 학습 영상 26개의 교차검증 결과는 4-2에 있다.
직접 찍은 영상 6개는 모델과 설정을 모두 정한 뒤에 찍었고, 결과를 본 뒤에 모델을 바꾸지 않았다. 유튜브 테스트에서 0.961이던 최종 모델이 여기서는 0.721이었다. 원인을 확인한 내용은 4-3에 있다.

![한 가지씩 고쳐 온 과정](results/figures/steps.png)

## 1. 환경과 설치

- Python **3.9** (3.9.25에서 실행), Windows 11, CPU
- 영상은 필요 없다. 관절 좌표(`data/raw_keypoints/*.npz`)가 저장소에 들어 있다.

```bash
conda create -n action python=3.9 -y
conda activate action
pip install -r requirements.txt
```

## 2. 학습과 평가 다시 실행하기

저장소의 맨 위 폴더에서 아래 순서대로 실행한다. 걸린 시간은 CPU에서 실제로 잰 값이다.

| 순서 | 명령 | 하는 일 | 시간 |
|---|---|---|---|
| 1 | `python scripts/f1_prepare_data.py` | 관절 좌표를 `p1_2`, `p1_3`으로 후처리하고 학습용과 테스트용 폴더로 나눔 | 4초 |
| 2 | `python scripts/f1b_prepare_untrimmed.py` | 자르지 않은 영상의 좌표 준비 (비교 실험용) | 3초 |
| 3 | `python scripts/p2_create_dataset.py` | 베이스라인용 1초 조각 만들기 | 1초 |
| 4 | `python scripts/p3_train_mlp.py` | 제공된 베이스라인 MLP 학습 | 6초 |
| 5 | `python scripts/f3_experiments.py` | 교차검증 실험 전체 (실험 0~5) | 약 10분 |
| 6 | `python scripts/f4_final_test.py` | 평가 때의 최종 모델 학습과 테스트 영상 3개 평가 | 33초 |
| 7 | `python scripts/p4_predict.py` | 테스트 영상 예측과 3D 화면 (아래 3번) | 5초 |
| 8 | `python scripts/f5_extra_analysis.py`<br>`python scripts/f6_make_figures.py` | 추가 분석, 그래프 | 약 5분 |
| 9 | `python scripts/f9_add_videos.py` | 평가 이후 추가한 영상 29개의 좌표를 준비하고 학습 14개, 테스트 15개로 나눔 | 7초 |
| 10 | `python scripts/f10_more_experiments.py` | 실험 6~9, 학습 영상 26개로 학습한 최종 모델 저장 | 약 17분 |
| 11 | `python scripts/f8_predict_my_video.py` | 직접 찍은 테스트 영상 6개의 평가와 원인 확인 (저장된 관절 좌표로 실행) | 약 2분 |
| 12 | `python scripts/f11_more_figures.py`<br>`python scripts/f12_unity_export.py` | 그래프, 유니티용 CSV | 11초 |

`p1_2 → p2 → p3 → p4` 순서는 그대로이고, `p1_2`와 `p1_3`은 1번이 불러서 실행한다.
저장소만 새로 복사한 폴더에서 결과와 모델을 지운 뒤 1번부터 12번까지 차례로 실행해, 저장소에 들어 있는 결과 파일과 같은 값이 나오는 것을 확인했다.
학습된 모델이 `checkpoints/`에 들어 있으므로, 예측만 보려면 1번 다음에 바로 7번을 실행해도 된다. 유니티용 CSV만 만들려면 1번, 9번, `f12_unity_export.py`만 실행해도 된다 (직접 찍은 영상의 CSV는 11번을 먼저 실행해야 만들어진다).
`f2_evaluate_test.py`는 4번에서 학습한 베이스라인 하나를 테스트 영상으로 평가하는 선택 단계이고, 뒤 단계는 이 결과를 쓰지 않는다.

## 3. 데모 실행 방법

### 3-1. 표와 3D 화면

```bash
python scripts/f1_prepare_data.py
python scripts/p4_predict.py
```

평가 때의 최종 모델(`final_mlp.pth`)이 테스트 영상 3개를 예측한 결과가 표로 나온다.

```
모델: final_mlp.pth   입력: 60프레임 × 99

          영상        정답        예측 결과  deadlift  lunge  squat_clean 맞힌 조각
   deadlift_05    deadlift    deadlift    O     0.803   0.12        0.077     17/20
      lunge_05       lunge       lunge    O     0.000   1.00        0.000     19/19
squat_clean_05 squat_clean squat_clean    O     0.001   0.00        0.999     15/15
```

이어서 브라우저로 http://localhost:8080 을 열면 `deadlift_05`의 3D 골격이 재생되고, 지금 순간의 예측과 확신도가 오른쪽에 나온다. 끝낼 때는 터미널에서 `Ctrl+C`를 누른다. 다른 영상을 보려면 `p4_predict.py` 위쪽의 `SHOW`를 바꾼다.

### 3-2. 유니티 사람 모델로 보기 (평가 이후 추가)

점과 선으로 그린 골격은 몸의 앞뒤가 헷갈려서, 3D 모션 과제의 유니티 프로젝트에서 관절 좌표를 사람 모델에 입혀 볼 수 있게 했다.

```bash
python scripts/f1_prepare_data.py
python scripts/f9_add_videos.py
python scripts/f12_unity_export.py
```

`data/unity_csv/original/`(영상에 찍힌 방향 그대로)과 `data/unity_csv/front/`(정면 맞춤 뒤)에 유튜브 테스트 영상 18개의 좌표가 CSV로 저장되고 (`f8_predict_my_video.py`를 먼저 실행했다면 직접 찍은 영상 6개도 함께), 프레임마다의 예측이 `<이름>_pred.csv`로 함께 저장된다. 예측에는 학습 영상 26개로 학습한 모델(`final26_mlp.pth`)과 앞뒤 조각 평균을 쓴다. 유니티에서 재생하는 방법은 [`unity/README.md`](unity/README.md)에 있다.

![정면 맞춤 전과 후](results/figures/unity_align.png)

위는 영상에 찍힌 방향 그대로, 아래는 정면 맞춤 뒤(모델에 넣는 자세)이다. 바닥의 화살표는 가슴이 향하는 방향이다.

### 3-3. 직접 찍은 영상 평가 (평가 이후 추가)

```bash
python scripts/f1_prepare_data.py
python scripts/f9_add_videos.py
python scripts/f8_predict_my_video.py
```

저장소에 들어 있는 직접 찍은 영상 6개의 관절 좌표(`data/raw_keypoints/*_21.npz`, `*_22.npz`)로 실행된다. 베이스라인, 평가 때의 최종 모델, 최종 모델을 시드 3개로 학습해 6개 영상을 예측하고, 틀린 원인을 확인하는 표와 그래프를 만든다. 직접 찍은 영상은 학습에 들어가지 않는다.

| 결과 파일 (`results/`) | 내용 |
|---|---|
| `my_test.csv`, `my_videos.csv`, `my_test_clips.csv` | 모델·시드별, 영상별, 조각별 결과 |
| `my_by_view.csv` | 찍은 방향과 동작별 예측 |
| `my_speed.csv`, `my_measure.csv`, `my_nearest.csv`, `my_remove.csv` | 원인 확인 (4-3) |
| `figures/my_test.png`, `figures/my_cause.png` | 그래프 |

다른 영상을 평가하려면 `data/my_videos/` 폴더를 만들어 `lunge_23.mp4`처럼 '클래스_번호' 이름으로 넣고 (01~15는 유튜브 영상, 21과 22는 이미 쓴 번호), 걸어 들어오는 장면이 있으면 `f8_predict_my_video.py` 위쪽의 `CUT`에 동작 구간(초)을 적은 뒤 실행한다. 이때는 영상에서 관절 좌표를 새로 뽑고, 예측을 표시한 영상을 `data/output/my_<이름>.mp4`로 저장한다.

`f7_demo_video.py`는 제출한 데모 영상을 만드는 코드이다. 직접 찍은 영상(`data/my_videos/`)과 유니티가 그린 그림(`data/unity_frames/`)이 있어야 제출한 것과 같은 영상이 나오고, 영상은 저장소에 올리지 않았다.

## 4. 결과 요약

### 4-1. 서술형 평가 때까지 (실험 0~5)

앞 실험에서 남은 문제를 찾아 한 번에 하나씩 바꿨다. 학습용 영상 12개의 영상 단위 교차검증으로 비교했다.

| 실험 | 찾은 문제 | 바꾼 것 | 교차검증 조각 정확도 |
|---|---|---|---|
| 0 | 검증에 뽑히는 영상에 따라 정확도가 0.00~0.98로 달라짐 | 영상 단위 교차검증 × 시드 3개 | 0.480 |
| 1 | 왼쪽을 보는 런지는 데드리프트, 오른쪽을 보는 런지는 스쿼트 클린으로 틀림 | 몸을 돌려 정면으로 맞춤 | 0.771 |
| 2 | 앞에 나온 다리가 영상마다 다름 | 좌우 반전으로 데이터 2배 | 0.867 |
| 3 | 1초에는 동작의 일부만 담김 (남은 오답 78개 중 41개가 런지→데드리프트) | 조각 길이 2초 | 0.899 |
| 4 | 다리가 가려진 영상이 약함. 후처리가 분류에 도움이 되는지 확인한 적이 없음 | 후처리를 뺌 | **0.969** |
| 5 | 남은 오답 15개 중 10개가 스쿼트 클린. MLP는 프레임 순서를 따로 다루지 않음 | MLP → LSTM | 0.904 (오답이 줄지 않아 선택하지 않음) |

실험 3은 런지→데드리프트 오답을 16%에서 12%로 줄였지만, 스쿼트 클린의 시작을 데드리프트로 보는 오답(7% → 9%)은 줄이지 못했다. 실험 5의 LSTM도 이 오답을 5개에서 9개로 늘렸다.

![단계마다의 혼동 행렬](results/figures/confusion_steps.png)

교차검증의 혼동 행렬을 단계마다 나란히 놓은 것이다 (시드 3개 합계, 행은 정답, 열은 예측). 주황 테두리는 그 단계에서 가장 많이 틀린 칸이다. 런지를 데드리프트로 틀린 조각이 96 → 79 → 41 → 27 → 2개로 줄었고, LSTM으로 바꾸면 26개로 다시 늘었다.

- **평가 때의 최종 모델** 정면 맞춤 + 좌우 반전 + 2초(60프레임) + 후처리 없음 + MLP (5,940 → 128 → 64 → 3)
- **테스트 영상 3개** 0.672 → 0.901. 남은 오답은 데드리프트 조각 60개 중 11개를 런지로, 5개를 스쿼트 클린으로 틀린 것이었다.
- **약한 조건** 좌표를 아래에서 30도 올려다보게 기울이면 0.767까지 떨어진다.

### 4-2. 서술형 평가 이후 (실험 6~9)

테스트 영상이 클래스당 1개뿐이어서 영상 29개를 더 모았다. 결과를 보기 전에 번호만으로 짝수는 테스트(15개), 홀수는 학습(14개)으로 나눴다.

| 실험 | 찾은 문제 | 바꾼 것 | 결과 (테스트 영상 18개의 조각 정확도) |
|---|---|---|---|
| 6 | 테스트 영상이 클래스당 1개라 0.901이 그 3개에서만 나오는 값인지 알 수 없음 | 테스트 영상 3개 → 18개 (모델은 그대로) | 0.901 → 0.859, 18개 중 17개. 가장 많이 틀린 칸이 스쿼트 클린→데드리프트(51개, 21%)로 바뀜 |
| 7 | 스쿼트 클린의 21%를 데드리프트로 틀리고, 손을 가슴 앞에 모은 런지(lunge_08)는 한 조각도 맞히지 못함 | 학습 영상 12개 → 26개 (설정은 그대로) | 0.859 → 0.933, 18개 중 18개. 스쿼트 클린→데드리프트 51개 → 12개, lunge_08 0% → 64% |
| 8 | 손을 모은 런지를 스쿼트 클린으로 틀림. 모델이 손 높이를 단서로 쓴다고 봄 | 팔꿈치부터 손끝까지의 좌표를 뺌 | 교차검증 0.819 → 0.868, 테스트 0.933 → 0.884. 스쿼트 클린과 데드리프트를 서로 바꾼 오답이 68개 → 102개로 늘어 **채택하지 않음** |
| 9 | 스쿼트 클린의 시작처럼 2초만으로는 알 수 없는 조각이 남음 | 예측할 때 앞뒤 2개 조각의 확률과 평균 | 교차검증 0.819 → 0.843, 테스트 0.933 → **0.961**. 스쿼트 클린→데드리프트 12개 → 1개. **채택** |

![테스트 영상과 학습 영상을 늘렸을 때의 혼동 행렬](results/figures/more_confusion.png)

테스트 영상의 혼동 행렬이다 (시드 3개 합계). 왼쪽과 가운데는 같은 모델이고 테스트 영상만 늘렸다. 가운데와 오른쪽은 같은 테스트 영상이고 학습 영상만 늘렸다.

![테스트 영상별 조각 정확도](results/figures/more_by_video.png)

- 학습 영상이 18개일 때는 0.836으로 오히려 떨어졌다. 먼저 넣은 6개를 하나씩 넣고 빼 보니 lunge_09 하나가 lunge_10을 0%로 만들었다 (`results/more_add_one.csv`). 이유는 찾지 못했다.
- 학습 영상 26개에서 손을 모은 lunge_11 하나만 빼면 lunge_08은 64%에서 다시 0%가 되고, lunge_13을 빼면 lunge_10이 77%에서 8%가 된다 (`results/more_remove_one.csv`). 영상 하나에 크게 좌우될 만큼 데이터가 여전히 적다.
- 학습 영상 26개로 교차검증을 다시 하면(0.819 ± 0.011, 같은 채널의 영상은 함께 뺌), 평가 때 고른 정면 맞춤, 좌우 반전, 2초, 후처리 없음, MLP 중 무엇을 되돌려도 차이가 0.03보다 작다. 그래도 테스트 영상의 사람을 세로축으로 돌려 넣으면 정면 맞춤을 뺀 모델은 0.941에서 0.489까지 떨어져서 정면 맞춤을 남겼다 (`results/more_rotation.csv`).
- **남은 오답** 손을 가슴 앞에 모은 런지(lunge_08, 64%)와 동작 사이에 숙인 채 쉬는 구간(deadlift_10의 4.5~8.0초)을 스쿼트 클린으로 틀린다.

![틀린 장면의 자세](results/figures/unity_failure.png)

- **주의할 점** 실험 8, 9의 채택 여부는 교차검증과 함께 테스트 영상 18개의 결과도 보고 정했으므로 0.961은 실제보다 높게 나왔을 수 있다. 설정을 모두 정한 뒤에 직접 찍은 영상 6개에서는 0.721이었다 (4-3).

### 4-3. 직접 찍은 영상으로 평가 (서술형 평가 이후)

유튜브 테스트 영상 18개는 실험 8, 9를 고르는 데도 썼으므로, 모델과 설정을 모두 정한 뒤에 테스트 영상을 직접 찍어 평가했다. 한 사람이 밀대를 들고 세 동작을 하는 것을 대각선 앞(21번)과 옆(22번)에서 찍은 6개이다. 결과를 본 뒤에 모델은 바꾸지 않았다.

| 영상 | 찍은 방향 | 베이스라인 | 평가 때의 최종 모델 | 최종 모델 | 최종 모델이 틀린 조각 (시드 3개 합계) |
|---|---|---|---|---|---|
| deadlift_21 | 대각선 앞 | 0.693 | 0.939 | 0.510 | 147개 중 스쿼트 클린 63, 런지 9 |
| deadlift_22 | 옆 | 1.000 | 1.000 | 1.000 | |
| lunge_21 | 대각선 앞 | 0.989 | 1.000 | 1.000 | |
| lunge_22 | 옆 | 0.925 | 1.000 | 1.000 | |
| squat_clean_21 | 대각선 앞 | 0.481 | 0.442 | 0.962 | 156개 중 데드리프트 6 |
| squat_clean_22 | 옆 | 0.562 | 0.577 | 0.160 | 156개 중 데드리프트 131 |
| 전체 (조각 정확도, 맞힌 영상) | | 0.733, 6 / 6 | 0.784, 5 / 6 | 0.721, 4.7 / 6 | |

![직접 찍은 영상별 정확도와 시간에 따른 예측](results/figures/my_test.png)

- 런지는 두 방향 모두 100%였고, 오답은 데드리프트와 스쿼트 클린 사이에서 나왔다.
- 학습 영상을 12개에서 26개로 늘린 효과(유튜브 테스트 0.859 → 0.933)가 직접 찍은 영상에서는 나타나지 않았다 (0.784 → 0.724). squat_clean_21은 44%에서 96%로 올랐지만 deadlift_21은 94%에서 51%로, squat_clean_22는 58%에서 16%로 떨어졌다.
- 베이스라인은 조각 정확도가 낮아도(0.733) 영상 6개의 답을 모두 맞혔다. 영상의 답은 조각 확률의 평균으로 정하므로, 조각의 절반 정도만 맞아도 영상은 맞을 수 있다.

틀린 원인을 한 가지씩 확인했다. 확인에 쓴 표는 모두 `results/`에 있다.

| 확인한 것 | 방법 (한 가지만 바꿈) | 결과 | 판단 |
|---|---|---|---|
| 동작이 느려서 틀렸는가 | 좌표를 1.5배, 2배, 3배 빠르게 바꿔 같은 모델로 예측 (`my_speed.csv`) | squat_clean_22는 16% → 3% → 0% → 0% | 아니다. 속도는 원인이 아니다 |
| 찍은 방향이 같은 학습 영상을 따라가는가 | 조각마다 가장 가까운 학습 조각을 찾고(`my_nearest.csv`), 그 영상을 빼고 다시 학습 (`my_remove.csv`) | 대각선 앞의 두 영상 모두 대각선 앞에서 찍힌 squat_clean_11이 가장 가까웠다. 이 영상을 빼면 deadlift_21은 51% → 94%, squat_clean_21은 96% → 58% | 맞다. 동작보다 방향이 같은 학습 영상 하나에 답이 좌우된다 |
| 옆에서 찍은 스쿼트 클린도 같은 이유인가 | 가장 가까웠던 deadlift_11(옆에서 찍힘)을 빼고 다시 학습 | 16% → 9%. 그대로 틀린다 | 아니다. 원인을 확인하지 못했다 |
| 동작과 좌표가 학습 영상과 다른가 | 관절 속도, 무릎 각도, 손목 높이, 골반 너비를 학습 영상과 비교 (`my_measure.csv`) | 스쿼트 클린의 관절 속도 0.55~0.61 m/s (학습 평균 1.41, 가장 느린 영상 0.53), 가장 굽힌 무릎 80~91도 (학습 평균 69도). 같은 사람의 골반 너비가 대각선 앞 0.22~0.25 m, 옆 0.15~0.16 m로 추정된다 | 밀대로 한 스쿼트 클린은 학습 영상 중 가장 느리고 얕은 쪽이다. 좌표가 찍은 방향에 따라 달라져 정면 맞춤으로도 같아지지 않는다 |

![직접 찍은 영상과 학습 영상의 동작 크기 비교](results/figures/my_cause.png)

- **해석** 유튜브 테스트의 0.961은 처음 보는 사람과 도구에서의 성능보다 높은 값이었다. 가벼운 도구로 천천히 하는 스쿼트 클린과 데드리프트는 자세가 비슷해서, 지금 모델은 동작보다 찍은 방향이 같은 학습 영상에 따라 답한다.
- **한계** 직접 찍은 영상은 6개이고 한 사람뿐이다. 옆에서 찍은 스쿼트 클린을 틀리는 원인은 확인하지 못했다. 가벼운 도구로 천천히 하는 영상을 방향마다 클래스가 고르게 들어가도록 모으는 것과, 찍은 방향에 덜 좌우되는 입력을 교차검증으로 다시 비교하는 것은 하지 못했다.

## 데이터

유튜브 영상 44개를 동작 구간 59개로 잘라 사용했다. 저작권 때문에 영상은 올리지 않고 주소, 사용 구간, 관절 좌표만 올렸다. 직접 찍은 테스트 영상 6개도 영상은 올리지 않고 관절 좌표만 올렸다.

### 평가 때의 영상 15개 (24구간)

사용 구간은 [`scripts/f1_prepare_data.py`](scripts/f1_prepare_data.py)의 `CLIPS`, 구간별 정보는 [`results/dataset_table.csv`](results/dataset_table.csv)에 있다.

| 번호 | 데드리프트 | 런지 | 스쿼트 클린 | 용도 |
|---|---|---|---|---|
| 01 | [yPqv3ejnZvc](https://youtu.be/yPqv3ejnZvc) | [BvnVtpQkrHE](https://youtu.be/BvnVtpQkrHE) | [7fHb7lDvUHI](https://youtu.be/7fHb7lDvUHI) | 학습 |
| 02 | [1ZXobu7JvvE](https://youtu.be/1ZXobu7JvvE) | [wkPpcAqvats](https://youtu.be/wkPpcAqvats) | [Yohb8FOHwAA](https://youtu.be/Yohb8FOHwAA) | 학습 |
| 03 | [HNH_5x0YQ1o](https://youtu.be/HNH_5x0YQ1o) | [3TM-vVWuLYE](https://youtu.be/3TM-vVWuLYE) | [bEIaRmnhW-w](https://youtu.be/bEIaRmnhW-w) | 학습 |
| 04 | [g5u75sgpn04](https://youtu.be/g5u75sgpn04) | [GA-GIqoOWek](https://youtu.be/GA-GIqoOWek) | [rUE8tA4H92M](https://youtu.be/rUE8tA4H92M) | 학습 |
| 05 | [6rIn__PHAYQ](https://youtu.be/6rIn__PHAYQ) | [2zveAzT22Uk](https://youtu.be/2zveAzT22Uk) | [bo3LFupX-AI](https://youtu.be/bo3LFupX-AI) | **테스트** |

### 평가 이후 추가한 영상 29개 (35구간)

사용 구간과 구간을 정한 이유는 [`scripts/f9_add_videos.py`](scripts/f9_add_videos.py)의 `NEW_CLIPS`, 구간별 정보는 [`results/more_dataset_table.csv`](results/more_dataset_table.csv)에 있다.
제목 화면, 말로 설명하는 장면, 틀린 자세 시범, 바벨을 잡고 멈춘 자세는 잘라 냈다. 번호가 홀수이면 학습, 짝수이면 테스트이다.

| 영상 | 클래스 | 용도 | 주소 | 사용 구간 (초) | 보는 방향 | 도구 |
|---|---|---|---|---|---|---|
| deadlift_06 | 데드리프트 | **테스트** | [PvHeu-YOGP8](https://youtu.be/PvHeu-YOGP8) | 10.5~15.4 | 정면 | 바벨 |
| deadlift_07 | 데드리프트 | 학습 | [sNSKqInTi_8](https://youtu.be/sNSKqInTi_8) | 13.5~19.2 | 대각선 앞 | 바벨 |
| deadlift_08 | 데드리프트 | **테스트** | [xAL7lHwj30E](https://youtu.be/xAL7lHwj30E) | 0.0~12.0 | 대각선 앞 | 덤벨 |
| deadlift_09 | 데드리프트 | 학습 | [7-fSn15_KV8](https://youtu.be/7-fSn15_KV8) | 1.8~11.5 | 대각선 앞 | 바벨 |
| deadlift_10 | 데드리프트 | **테스트** | [OVORzBFllJg](https://youtu.be/OVORzBFllJg) | 3.0~15.0 | 옆 | 바벨 |
| deadlift_11 | 데드리프트 | 학습 | [IAIKLIN6J9A](https://youtu.be/IAIKLIN6J9A) | 6.8~10.4, 14.0~17.4, 21.0~24.2 | 옆 | 덤벨 |
| deadlift_12 | 데드리프트 | **테스트** | [sGV_GMFFw0c](https://youtu.be/sGV_GMFFw0c) | 4.0~12.4 | 대각선 앞 | 바벨 |
| deadlift_13 | 데드리프트 | 학습 | [DVaBdfsOlJ8](https://youtu.be/DVaBdfsOlJ8) | 2.0~8.2 | 옆 | 바벨 |
| deadlift_14 | 데드리프트 | **테스트** | [2k8pXSJb7Kg](https://youtu.be/2k8pXSJb7Kg) | 0.5~12.5 | 옆 | 바벨 |
| lunge_06 | 런지 | **테스트** | [znEIXTGPCV0](https://youtu.be/znEIXTGPCV0) | 0.0~9.5 | 대각선 앞 | 맨몸 |
| lunge_07 | 런지 | 학습 | [LiUHNKvVL6M](https://youtu.be/LiUHNKvVL6M) | 0.0~12.0 | 대각선 앞 | 맨몸 |
| lunge_08 | 런지 | **테스트** | [zriYMBKtgbI](https://youtu.be/zriYMBKtgbI) | 14.8~18.6, 22.5~27.8 | 옆 | 맨몸 |
| lunge_09 | 런지 | 학습 | [TwEH620Pn6A](https://youtu.be/TwEH620Pn6A) | 0.0~4.55, 4.7~10.2 | 대각선 앞, 정면 | 덤벨 |
| lunge_10 | 런지 | **테스트** | [LcvfzU7lBVw](https://youtu.be/LcvfzU7lBVw) | 5.5~13.9 | 옆 | 맨몸 |
| lunge_11 | 런지 | 학습 | [LGPytZAHTxo](https://youtu.be/LGPytZAHTxo) | 14.4~24.4 | 옆 | 맨몸 |
| lunge_12 | 런지 | **테스트** | [x9uhdK9eTqE](https://youtu.be/x9uhdK9eTqE) | 1.0~7.4, 7.55~10.55, 10.7~14.8 | 옆, 대각선 뒤, 대각선 앞 | 덤벨 |
| lunge_13 | 런지 | 학습 | [Qo2J__a9ue8](https://youtu.be/Qo2J__a9ue8) | 0.0~11.5 | 옆 | 덤벨 |
| lunge_14 | 런지 | **테스트** | [DfG2u6-vwOE](https://youtu.be/DfG2u6-vwOE) | 0.0~5.2 | 대각선 앞 | 덤벨 |
| lunge_15 | 런지 | 학습 | [UT-I0UirioQ](https://youtu.be/UT-I0UirioQ) | 0.0~8.8 | 정면 | 맨몸 |
| squat_clean_06 | 스쿼트 클린 | **테스트** | [RHp1n34xqmQ](https://youtu.be/RHp1n34xqmQ) | 5.5~11.3 | 정면 | 바벨 |
| squat_clean_07 | 스쿼트 클린 | 학습 | [BN3emFx5IzA](https://youtu.be/BN3emFx5IzA) | 4.8~9.6 | 대각선 앞 | 바벨 |
| squat_clean_08 | 스쿼트 클린 | **테스트** | [g9Y8QwctmhU](https://youtu.be/g9Y8QwctmhU) | 31.0~41.6 | 대각선 앞 | 바벨 |
| squat_clean_09 | 스쿼트 클린 | 학습 | [Ty14ogq_Vok](https://youtu.be/Ty14ogq_Vok) | 1.0~3.9 | 대각선 앞 | 바벨 |
| squat_clean_10 | 스쿼트 클린 | **테스트** | [f-JSDhi9Fq0](https://youtu.be/f-JSDhi9Fq0) | 0.0~4.9 | 대각선 앞 | 바벨 |
| squat_clean_11 | 스쿼트 클린 | 학습 | [21qTUlicEHI](https://youtu.be/21qTUlicEHI) | 0.7~13.6 | 대각선 앞 | 바벨 |
| squat_clean_12 | 스쿼트 클린 | **테스트** | [bNjc4_EGn_E](https://youtu.be/bNjc4_EGn_E) | 0.4~11.4 | 대각선 뒤 | 바벨 |
| squat_clean_13 | 스쿼트 클린 | 학습 | [oGuyeayzp5M](https://youtu.be/oGuyeayzp5M) | 4.0~9.3 | 정면 | 바벨 |
| squat_clean_14 | 스쿼트 클린 | **테스트** | [IRjfBWlrnEE](https://youtu.be/IRjfBWlrnEE) | 0.0~9.1 | 정면 | 바벨 |
| squat_clean_15 | 스쿼트 클린 | 학습 | [zBu9gAIEiEg](https://youtu.be/zBu9gAIEiEg) | 4.3~7.95 | 대각선 앞 | 바벨 |

테스트 영상 18개는 학습 영상과 원본이 다르고 올린 채널도 다르다. 추가한 영상 중 기존 영상과 채널이 같은 squat_clean_13과 squat_clean_09는 둘 다 학습 영상이다.

### 직접 찍은 테스트 영상 6개 (평가 이후)

한 사람이 실내에서 세 동작을 하는 것을 휴대폰(세로 1080×1920, 30fps)을 고정해 두 방향에서 찍었다. 데드리프트와 스쿼트 클린은 밀대를 들고, 런지는 밀대 없이 손을 허리에 두고 했다. 학습에는 쓰지 않았다.
걸어 들어오고 나가는 부분은 예측을 돌리기 전에 화면만 보고 잘랐고, 구간은 [`scripts/f8_predict_my_video.py`](scripts/f8_predict_my_video.py)의 `CUT`에 있다.

| 영상 | 클래스 | 찍은 방향 | 도구 | 사용 구간 (초) | 2초 조각 | 믿을 수 없는 다리 값 |
|---|---|---|---|---|---|---|
| deadlift_21 | 데드리프트 | 대각선 앞 | 밀대 | 3.5~29.5 | 49 | 2.0% |
| deadlift_22 | 데드리프트 | 옆 | 밀대 | 2.5~23.5 | 39 | 51.4% |
| lunge_21 | 런지 | 대각선 앞 | 맨몸 | 3.0~19.0 | 29 | 14.8% |
| lunge_22 | 런지 | 옆 | 맨몸 | 3.0~19.0 | 29 | 6.1% |
| squat_clean_21 | 스쿼트 클린 | 대각선 앞 | 밀대 | 3.0~30.5 | 52 | 0.5% |
| squat_clean_22 | 스쿼트 클린 | 옆 | 밀대 | 2.0~29.8 | 52 | 51.8% |

믿을 수 없는 다리 값은 다리 관절의 visibility가 낮은 값의 비율이다 (`results/my_videos.csv`). 옆에서 찍으면 카메라에서 먼 쪽 다리가 가려져 높아진다.

npz 파일의 `data`는 한 줄에 `[프레임, 관절 번호, x, y, z, visibility]`, `image`는 화면 속 위치 `[x, y]`이다. `full_*.npz`는 자르지 않은 영상의 좌표이다.

## 폴더 구성

```
README.md, requirements.txt
checkpoints/
  best_mlp.pth          p3 로 학습한 베이스라인
  baseline_mlp.pth      테스트에 쓴 베이스라인 (학습 12개, 시드 0)
  final_mlp.pth         평가 때의 최종 모델 (학습 12개, 시드 0)
  final26_mlp.pth       평가 이후의 최종 모델 (학습 26개, 시드 0)
data/raw_keypoints/     관절 좌표 (npz). *_21, *_22 는 직접 찍은 영상
data/dataset/labels.json
scripts/
  p1_create_raw_keypoints.py      영상 → 3D 관절 좌표              제공된 코드 + 수정
  p1_2_post_processing.py         높이 보정                       제공된 코드 + 수정 (3D 모션 과제)
  p1_3_extra_post_processing.py   추가 후처리                     직접 작성 (3D 모션 과제)
  p2_create_dataset.py            1초 조각 만들기                 제공된 코드 + 수정
  p3_train_mlp.py                 베이스라인 MLP                  제공된 코드
  p4_predict.py                   최종 모델 예측과 3D 화면          제공된 코드 + 수정
  f1 ~ f6                         데이터 준비, 실험 0~5, 테스트, 분석, 그래프
  f7_demo_video.py                데모 영상 만들기 (원본 영상 필요)
  f8_predict_my_video.py          평가 이후: 직접 찍은 테스트 영상 평가와 원인 확인
  f9_add_videos.py                평가 이후: 추가 영상 29개 준비
  f10_more_experiments.py         평가 이후: 실험 6~9
  f11_more_figures.py             평가 이후: 그래프
  f12_unity_export.py             평가 이후: 유니티용 CSV 내보내기
unity/                            관절 좌표를 사람 모델로 그리는 유니티 코드 (C#)
utils/viser_test.py               3D 골격 화면                    제공된 코드
view_motion.py, compare_motion.py   후처리 전후 비교 (3D 모션 과제)
results/                          실험 결과(csv)와 그래프
```

## 다시 실행할 때 알아 둘 점

- 시드를 고정했고 점수가 좋은 epoch를 고르지 않으므로 같은 환경에서는 같은 숫자가 나온다. CPU 종류나 라이브러리 버전이 다르면 소수점 아래 숫자가 조금 다를 수 있다.
- 5번과 10번은 프로세스 8개로 나눠서 실행한다. 메모리가 부족하면 `f3_experiments.py`, `f10_more_experiments.py`의 `WORKERS`를 줄인다.
- 그래프의 한글은 맑은 고딕을 쓴다. 다른 운영체제에서 글꼴이 없으면 글자가 네모로 보일 수 있다.
- 표의 시간은 유니티 없이 잰 값이다. 유니티 프로젝트가 있으면 12번의 `f12_unity_export.py`가 프레임 그림까지 만들어 4~5분쯤 더 걸린다.
- `results/figures/unity_*.png`는 유니티가 그린 그림을 묶은 것이다. 유니티 프로젝트가 없으면 12번을 실행해도 이 두 그림은 다시 만들어지지 않고, 저장소에 들어 있는 그림이 그대로 남는다.
