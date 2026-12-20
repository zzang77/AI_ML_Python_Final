# 유니티에서 관절 좌표를 사람 모델로 보기

점과 선으로 그린 골격은 몸의 앞과 뒤가 헷갈린다. 3D 모션 과제의 유니티 프로젝트에서 관절 좌표를 사람 모델에 입히면 얼굴과 발끝이 보여서 어느 쪽을 보는지 바로 알 수 있다. 이 프로젝트에서는 두 가지를 확인하는 데 썼다.

1. 정면 맞춤을 하면 서로 다른 방향으로 찍힌 영상이 실제로 같은 방향으로 돌아가는지 (`results/figures/unity_align.png`)
2. 모델이 틀린 장면이 어떤 자세인지 (`results/figures/unity_failure.png`)

![유니티에서 재생한 화면](play_example.png)

테스트 영상 lunge_08의 첫 구간을 재생한 화면이다. 손을 가슴 앞에 모은 런지를 스쿼트 클린으로 틀린 장면이고, 바닥의 노란 화살표는 몸의 앞쪽이다.

## 들어 있는 파일

| 파일 | 하는 일 |
|---|---|
| `Assets/Scripts/Final/FinalMotionData.cs` | 좌표 CSV(`frame,landmark,x,y,z,visibility`)와 예측 CSV(`<이름>_pred.csv`) 읽기 |
| `Assets/Scripts/Final/FinalAvatarStage.cs` | 바닥과 조명, 몸의 앞쪽을 가리키는 화살표 만들기. 관절 좌표를 사람 모델의 뼈에 입히기 |
| `Assets/Scripts/Final/FinalDemoPlayer.cs` | Play 모드에서 CSV를 차례로 재생하고, 지금 프레임의 예측과 확률, 정답 여부를 화면에 표시 |
| `Assets/Editor/FinalAvatarRender.cs` | 창을 띄우지 않고 모든 프레임을 그림(JPG)으로 저장. `Final Project` 메뉴 |

직접 작성한 C# 파일만 올렸다. 사람 모델(`Assets/Ch03_nonPBR@T-Pose.fbx`)과 3D 모션 과제에서 제공된 코드는 들어 있지 않다. 관절 좌표를 뼈의 회전으로 바꾸는 부분은 과제의 코드(`BlazePoseSkeletonBuilder.BuildHumanoidMapping`, `BlazeDataExtraction.CaptureRestPose`, `BlazeDataExtraction.UpdateBlazePose`)를 불러서 쓴다.

## 실행 방법

Unity 2022.3.62f3에서 실행했다.

1. 이 폴더의 `Assets/` 아래 파일을 3D 모션 과제 유니티 프로젝트의 `Assets/` 아래 같은 위치에 복사한다.
2. 저장소 폴더에서 CSV를 만든다.

   ```bash
   python scripts/f1_prepare_data.py
   python scripts/f9_add_videos.py
   python scripts/f12_unity_export.py
   ```

   `data/unity_csv/original/`에 유튜브 테스트 영상 18개(24구간)의 좌표와 예측이 저장된다. 비교용 학습 영상 4구간의 좌표도 예측 없이 함께 저장된다. `python scripts/f8_predict_my_video.py`를 먼저 실행했다면 직접 찍은 테스트 영상 6개의 좌표와 예측도 함께 저장된다.
3. 이 CSV를 유니티 프로젝트의 `Assets/StreamingAssets/FinalDemo/` 폴더에 넣는다. `f12_unity_export.py` 위쪽의 `UNITY_PROJECT`가 유니티 프로젝트의 위치와 같으면 2번에서 테스트 24구간(직접 찍은 영상까지 내보냈다면 30구간)이 자동으로 복사된다.
4. 유니티 메뉴에서 `Final Project > Open Demo Scene`을 누른다. 장면(`Assets/Scenes/FinalDemo.unity`)이 없으면 새로 만들어진다.
5. ▶(Play)를 누르면 폴더에 넣은 구간이 차례로 재생되고, 왼쪽 위에 지금 프레임의 예측과 확률, 정답 여부가 나온다.

| 키 | 동작 |
|---|---|
| Space | 일시정지 |
| ↑ / ↓ | 이전 / 다음 구간 |
| ← / → | 카메라를 사람 둘레로 돌리기 |
| Home | 영상을 찍은 카메라의 위치로 돌아가기 |

## 그림으로 저장하기

`f12_unity_export.py`의 `RENDER = True`이면 유니티를 창 없이 실행해 모든 프레임을 `data/unity_frames/`에 그림으로 저장한다 (유니티 창이 열려 있으면 닫고 실행한다). 직접 실행할 때의 명령은 아래와 같다.

```bash
Unity.exe -batchmode -projectPath <유니티 프로젝트> -executeMethod FinalAvatarRender.Run -csvDir <CSV 폴더> -outDir <그림 폴더> -size 480 -camYaw 0 -camPitch 10 -camDist 4.6 -quit
```

`-camYaw 0`은 영상을 찍은 카메라의 위치이다. 정면 맞춤 뒤의 좌표(`data/unity_csv/front/`)는 모든 영상에 같은 값(220)을 써서 같은 방향에서 보았다.
