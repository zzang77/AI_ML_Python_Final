# scripts/download_and_extract.py

import os
import re  # [수정] 파일 이름 정리용
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
DOWNLOAD_DIR = os.path.join(ROOT, "data", "downloads")  # [수정] 자르기 전 원본 영상을 두는 곳 (직접 받은 영상도 여기에)

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url, name=None, out_dir=RAW_VIDEO_DIR):
    # [수정] name 을 지정하면 그 이름으로 저장 (예: "frontkick_01")
    #        지정하지 않으면 원래처럼 영상 제목으로 저장
    #        Windows 파일 이름에 쓸 수 없는 문자(? : * 등)는 _ 로 바꿈
    #        out_dir: 저장할 폴더
    yt = YouTube(url)
    if name is None:
        name = re.sub(r'[\\/:*?"<>|\s]+', "_", yt.title)
    os.makedirs(out_dir, exist_ok=True)
    filepath = f"{out_dir}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=out_dir,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def trim_video(src_path, dst_path, start_sec=0, end_sec=None, target_fps=30, max_side=None):
    # [수정] 영상에서 start_sec ~ end_sec 구간만 잘라 새 mp4 로 저장
    #        - 강좌 영상의 설명 장면을 빼고 동작 구간만 쓰기 위해
    #        - end_sec 가 None 이면 영상 끝까지
    #        - 원본이 30fps 보다 빠르면(예: 60fps) 프레임을 건너뛰어 30fps 로 맞춤
    #          (학습 데이터는 30프레임씩 자르므로, 모든 영상의 30프레임이 같은 시간(1초)이 되도록)
    cap = cv2.VideoCapture(src_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"영상을 열 수 없습니다: {src_path}")
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)   # [수정] 휴대폰 세로 영상이 옆으로 누운 채 읽히지 않게, 저장된 회전 정보를 적용
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_fps = min(fps, target_fps)
    step = fps / out_fps                      # 60fps -> 2 (한 프레임씩 건너뜀), 30fps 이하 -> 1
    out = None

    start_f = int(start_sec * fps)
    end_f = int(end_sec * fps) if end_sec is not None else float("inf")
    f, written, next_keep = 0, 0, start_f
    while True:
        ret, frame = cap.read()
        if not ret or f >= end_f:
            break
        if f >= next_keep:
            if out is None:
                # [수정] 저장 크기를 실제로 읽힌 화면에서 정함 (회전 정보가 적용된 세로 영상도 맞게 저장).
                #        max_side 를 주면 휴대폰의 4K 영상처럼 큰 영상을 긴 쪽이 max_side 가 되게 줄인다 (기본값 None 은 그대로)
                h, w = frame.shape[:2]
                scale = min(1.0, max_side / max(w, h)) if max_side else 1.0
                if scale < 1:
                    w, h = int(round(w * scale / 2)) * 2, int(round(h * scale / 2)) * 2
                out = cv2.VideoWriter(dst_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
            out.write(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA) if frame.shape[:2] != (h, w) else frame)
            written += 1
            next_keep += step
        f += 1
    cap.release()
    if out is not None:
        out.release()

    end_txt = f"{end_sec}s" if end_sec is not None else "끝"
    print(f"✂ {os.path.basename(src_path)}: {start_sec}s~{end_txt}, {fps:.0f}fps → {out_fps:.0f}fps, "
          f"{written} frames → {dst_path}")
    if written == 0:
        if os.path.exists(dst_path):
            os.remove(dst_path)               # 빈 파일이 남으면 다음 실행 때 '이미 준비됨'으로 건너뛰므로 삭제
        print("⚠ 저장된 프레임이 없습니다. 시작/끝 초를 확인하세요.")


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []
    image_rows = []   # [수정] 화면 안 2D 위치 (0~1, 화면 밖이면 0보다 작거나 1보다 큼) → p1_3 에서 '화면 밖 관절' 찾기용

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for lm2d in res.pose_landmarks.landmark:          # [수정] 같은 프레임의 2D 위치도 함께 저장
                image_rows.append([lm2d.x, lm2d.y])
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    # [수정] image 를 따로 저장 (data 는 원래 형식 그대로라 p1_2, compare_motion 은 바뀌지 않음)
    np.savez(out_path, data=df.to_numpy(), image=np.array(image_rows))
    print(f"📌 Saved 3D keypoints → {out_path}")

# [수정] 원래 main() (교수님 예시 유튜브 주소) 은 아래에 주석으로 남겨 둠
# def main():
#     # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
#     # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
#     # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
#     # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
#     # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
#     # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
#     # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
#     #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
#     #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
#     #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
#     #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
#     #             ]
#     #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
#     # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
#     #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
#     #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
#     # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
#     #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
#     #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
#     url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
#     for url in url_list:
#         video_path, name = download_youtube(url)
#         extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
#         # Optional : Diverse Types of Data


# [수정] 새 main(): 영상 준비(다운로드, 구간 자르기, 30fps 통일) → 키포인트 추출
#
#   방법 1) 직접 받은 영상: data/downloads 에 넣고 LOCAL_VIDEOS 에 적는다
#           "저장할 이름": ("받은 파일 이름", 시작 초, 끝 초)     끝 초에 None 을 쓰면 영상 끝까지
#   방법 2) 유튜브 주소: YOUTUBE_VIDEOS 에 적으면 자동으로 받아서 자른다
#           "저장할 이름": ("유튜브 주소", 시작 초, 끝 초)  또는  "저장할 이름": "유튜브 주소" (전체)
#   왼발로 차는 영상은 이름 끝에 _L 을 붙인다 (p1_2 에서 오른발 기준으로 반전)
#   이미 준비된 영상, 이미 .npz 가 있는 영상은 건너뛰므로 영상을 추가한 뒤 다시 실행해도 된다
LOCAL_VIDEOS = {
    "sidekick_01": ("sidekick_src1.mp4", 0, None),      # 옆차기 연습 영상 전체 (오른발로 참, 22.6초)

    # 영상을 추가할 때 예시 (앞의 # 을 지우고 이름/초를 바꿔서 사용)
    # "frontkick_01":    ("kicks_lesson.mp4", 30, 45),
    # "roundhouse_01":   ("kicks_lesson.mp4", 62, 75),  # 같은 원본에서 다른 구간도 가능
    # "roundhouse_02_L": ("roundhouse_src.mp4", 10, 22),  # 왼발로 차는 영상은 이름 끝에 _L
}

YOUTUBE_VIDEOS = {
    # "sidekick_02_L": ("https://www.youtube.com/shorts/......", 0, None),
}


def main():
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)

    # 1-1) 직접 받은 영상: 구간 자르기 + 30fps 통일 → data/raw_videos/이름.mp4
    for name, (filename, start_sec, end_sec) in LOCAL_VIDEOS.items():
        clip_path = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
        if os.path.exists(clip_path):
            print(f"이미 준비됨: {name}.mp4")
            continue
        src_path = os.path.join(DOWNLOAD_DIR, filename)
        if not os.path.exists(src_path):
            # [수정] 파일 이름이 틀렸을 때 멈추지 않고, downloads 폴더에 실제로 있는 파일을 보여줌
            print(f"⚠ 파일이 없습니다: {src_path}")
            print(f"   downloads 폴더에 있는 파일: {os.listdir(DOWNLOAD_DIR)}")
            continue
        trim_video(src_path, clip_path, start_sec, end_sec)

    # 1-2) 유튜브 영상: 다운로드 → 구간 자르기 + 30fps 통일
    for name, spec in YOUTUBE_VIDEOS.items():
        clip_path = os.path.join(RAW_VIDEO_DIR, f"{name}.mp4")
        if os.path.exists(clip_path):
            print(f"이미 준비됨: {name}.mp4")
            continue
        url, start_sec, end_sec = (spec, 0, None) if isinstance(spec, str) else spec
        full_path, _ = download_youtube(url, name, DOWNLOAD_DIR)
        trim_video(full_path, clip_path, start_sec, end_sec)

    # 2) data/raw_videos 안의 모든 영상에서 키포인트 추출
    videos = sorted(
        f for f in os.listdir(RAW_VIDEO_DIR)
        if f.lower().endswith((".mp4", ".mov", ".webm", ".mkv", ".avi"))
    )
    print(f"영상 {len(videos)}개: {videos}")

    for f in videos:
        name = os.path.splitext(f)[0]
        if os.path.exists(os.path.join(RAW_KEYPOINT_DIR, f"{name}.npz")):
            print(f"이미 처리됨, 건너뜀: {f}")
            continue
        print(f"처리 중: {f}")
        extract_3d_keypoints(os.path.join(RAW_VIDEO_DIR, f), RAW_KEYPOINT_DIR, name)


if __name__ == "__main__":
    main()
