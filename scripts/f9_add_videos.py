"""
[기말 9단계] 서술형 평가 이후 추가: 새 영상 29개 준비  (▶ Run)

왜 추가했나: 테스트 영상이 클래스마다 1개(모두 3개)뿐이라 0.901 이라는 숫자를 믿기 어려웠고,
            학습 영상도 클래스마다 4개뿐이었다. 그래서 클래스마다 영상을 9~10개씩 더 모았다.
기존 실험(f3, f4)은 그대로 둔다: 기존 15개 영상의 결과는 바뀌지 않고, 새 영상은 이 파일과 f10 에서만 쓴다.

하는 일 (자르기, 좌표 추출, 후처리는 f1 의 함수를 그대로 사용)
  1) data/downloads/<원본>.mp4 에서 동작 구간만 자르고 30fps 로 맞춤
  2) MediaPipe 로 33개 관절의 3D 좌표 추출 → data/raw_keypoints/<이름>.npz
  3) data/processed/<이름>_raw.npy, _target.npy, _refined.npy 저장
  4) results/more_dataset_table.csv 에 영상별 정보 저장
data/raw_keypoints/<이름>.npz 가 이미 있으면 1), 2) 를 건너뛴다 (저장소에는 영상 대신 이 npz 를 올렸다).

나누는 규칙 (결과를 보기 전에 정함): 주소를 받은 순서대로 06번부터 번호를 붙이고,
  짝수 번호 = 새 테스트 영상 (학습에 절대 쓰지 않음), 홀수 번호 = 추가 학습 영상
"""
import sys
from multiprocessing import Pool
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import f1_prepare_data as f1

WORKERS = 8
MAX_SEC = 13      # 한 영상에서 쓰는 길이의 상한 (한 영상의 조각이 너무 많아지지 않게)

# 새 영상: 이름 → (주소, 채널). 29개 모두 채널이 다르다
NEW_SOURCES = {
    "lunge_06": ("https://www.youtube.com/shorts/znEIXTGPCV0", "Amber Demo Video"),
    "lunge_07": ("https://www.youtube.com/shorts/LiUHNKvVL6M", "The Run RX"),
    "lunge_08": ("https://www.youtube.com/shorts/zriYMBKtgbI", "Duke Health"),
    "lunge_09": ("https://www.youtube.com/shorts/TwEH620Pn6A", "No Cheat Gains"),
    "lunge_10": ("https://www.youtube.com/shorts/LcvfzU7lBVw", "Orillia Sports Medicine And Rehabilitation"),
    "lunge_11": ("https://www.youtube.com/shorts/LGPytZAHTxo", "Dan Welden"),
    "lunge_12": ("https://www.youtube.com/shorts/x9uhdK9eTqE", "The Strong Collective"),
    "lunge_13": ("https://www.youtube.com/shorts/Qo2J__a9ue8", "Prototype Training Systems"),
    "lunge_14": ("https://www.youtube.com/shorts/DfG2u6-vwOE", "Zach Tadel"),
    "lunge_15": ("https://www.youtube.com/shorts/UT-I0UirioQ", "Tone It Down"),
    "deadlift_06": ("https://www.youtube.com/shorts/PvHeu-YOGP8", "Sebastian Oreb"),
    "deadlift_07": ("https://www.youtube.com/shorts/sNSKqInTi_8", "Starting Strength"),
    "deadlift_08": ("https://www.youtube.com/watch?v=xAL7lHwj30E", "Onnit Academy"),
    "deadlift_09": ("https://www.youtube.com/shorts/7-fSn15_KV8", "Chelseas fitness"),
    "deadlift_10": ("https://www.youtube.com/shorts/OVORzBFllJg", "Michaela K."),
    "deadlift_11": ("https://www.youtube.com/shorts/IAIKLIN6J9A", "Jordyn Brown | CreateHER Club"),
    "deadlift_12": ("https://www.youtube.com/shorts/sGV_GMFFw0c", "Zuza"),
    "deadlift_13": ("https://www.youtube.com/shorts/DVaBdfsOlJ8", "Carlos T"),
    "deadlift_14": ("https://www.youtube.com/watch?v=2k8pXSJb7Kg", "Strengthblox Powerlifting"),
    "squat_clean_06": ("https://www.youtube.com/shorts/RHp1n34xqmQ", "Autistic crossfitter"),
    "squat_clean_07": ("https://www.youtube.com/shorts/BN3emFx5IzA", "CrossFit 190"),
    "squat_clean_08": ("https://www.youtube.com/watch?v=g9Y8QwctmhU", "Rogue Fitness"),
    "squat_clean_09": ("https://www.youtube.com/watch?v=Ty14ogq_Vok", "CrossFit"),
    "squat_clean_10": ("https://www.youtube.com/shorts/f-JSDhi9Fq0", "CrossFit Monarch X Functional strength training"),
    "squat_clean_11": ("https://www.youtube.com/watch?v=21qTUlicEHI", "Atomic Athlete"),
    "squat_clean_12": ("https://www.youtube.com/shorts/bNjc4_EGn_E", "Triangle CrossFit"),
    "squat_clean_13": ("https://www.youtube.com/watch?v=oGuyeayzp5M", "Fitness Pain Free"),
    "squat_clean_14": ("https://www.youtube.com/shorts/IRjfBWlrnEE", "CrossFit Ipswich"),
    "squat_clean_15": ("https://www.youtube.com/shorts/zBu9gAIEiEg", "Monroe Miller"),
}

# 기존 15개 영상의 채널 (새 영상과 같은 채널이 있는지 확인하려고 적어 둠)
OLD_CHANNELS = {
    "squat_clean_01": "Hunger in the Wild Gym", "squat_clean_02": "Gymshark", "squat_clean_03": "Fitness Pain Free",
    "squat_clean_04": "Marni Thurston", "squat_clean_05": "Team BodyBox",
    "lunge_01": "Dr. Chris Pieton || Pelvic Floor PT", "lunge_02": "Face-Off Fitness", "lunge_03": "Live Lean TV Daily Exercises",
    "lunge_04": "BSR Physical Therapy", "lunge_05": "Evolution Physical Therapy & Fitness",
    "deadlift_01": "National Academy of Sports Medicine (NASM)", "deadlift_02": "CrossFit", "deadlift_03": "Gym with shanu",
    "deadlift_04": "Sennergy Health Training", "deadlift_05": "FostaFit",
}


def channel_of(source):
    return NEW_SOURCES[source][1] if source in NEW_SOURCES else OLD_CHANNELS[source]


# 동작 구간: 이름 → (시작 초, 끝 초, 보는 방향, 도구, 구간을 이렇게 정한 이유)
# 영상을 0.25~1.5초 간격의 장면으로 뽑아 직접 보고 정했다. 화면이 바뀌는 시각은 프레임 차이로 확인했다.
NEW_CLIPS = {
    "lunge_06":  (0.0, 9.5, "대각선 앞", "맨몸", "전체 사용"),
    "lunge_07":  (0.0, 12.0, "대각선 앞", "맨몸", "15초 중 12초만 사용"),
    "lunge_08a": (14.8, 18.6, "옆", "맨몸", "앞 14.8초는 제목 화면과 다리·상체만 나오는 장면"),
    "lunge_08b": (22.5, 27.8, "옆", "맨몸", "18.7~22.4초는 다리만 나오는 장면"),
    "lunge_09a": (0.0, 4.55, "대각선 앞", "덤벨", "4.6초에 장소와 각도가 바뀜"),
    "lunge_09b": (4.7, 10.2, "정면", "덤벨", "같은 사람, 다른 장소"),
    "lunge_10":  (5.5, 13.9, "옆", "맨몸", "앞 5.4초는 로고. 사람이 작게 나옴"),
    "lunge_11":  (14.4, 24.4, "옆", "맨몸", "앞부분은 틀린 자세 시범이라 제외"),
    "lunge_12a": (1.0, 7.4, "옆", "덤벨", "7.5초와 10.6초에 카메라 위치가 바뀜"),
    "lunge_12b": (7.55, 10.55, "대각선 뒤", "덤벨", ""),
    "lunge_12c": (10.7, 14.8, "대각선 앞", "덤벨", ""),
    "lunge_13":  (0.0, 11.5, "옆", "덤벨", "전체 사용"),
    "lunge_14":  (0.0, 5.2, "대각선 앞", "덤벨", "전체 사용"),
    "lunge_15":  (0.0, 8.8, "정면", "맨몸", "전체 사용"),
    "deadlift_06":  (10.5, 15.4, "정면", "바벨", "걸어 들어오는 장면과 바벨을 잡고 멈춘 시간 제외. 사람이 작게 나옴"),
    "deadlift_07":  (13.5, 19.2, "대각선 앞", "바벨", "앞 13초는 서 있거나 바벨을 잡고 멈춘 자세"),
    "deadlift_08":  (0.0, 12.0, "대각선 앞", "덤벨", "덤벨 루마니안 데드리프트. 16초 중 12초만 사용"),
    "deadlift_09":  (1.8, 11.5, "대각선 앞", "바벨", "앞 1.8초는 걸어 들어오는 뒷모습"),
    "deadlift_10":  (3.0, 15.0, "옆", "바벨", "카메라가 바닥 가까이에 있음. 16.6초부터는 다른 장면"),
    "deadlift_11a": (6.8, 10.4, "옆", "덤벨", "덤벨 루마니안 데드리프트. 틀린 자세 시범은 빼고 맞는 자세 3회만 사용"),
    "deadlift_11b": (14.0, 17.4, "옆", "덤벨", ""),
    "deadlift_11c": (21.0, 24.2, "옆", "덤벨", ""),
    "deadlift_12":  (4.0, 12.4, "대각선 앞", "바벨", "앞 4초는 바벨을 잡고 멈춘 자세. 원판이 다리를 가림"),
    "deadlift_13":  (2.0, 8.2, "옆", "바벨", "카메라가 바닥에 놓여 있음"),
    "deadlift_14":  (0.5, 12.5, "옆", "바벨", "16초 중 12초만 사용. 원판이 정강이를 가림"),
    "squat_clean_06": (5.5, 11.3, "정면", "바벨", "바벨을 잡고 멈춘 5.5초 제외. 사람이 작고 뒤에 다른 사람들이 있음"),
    "squat_clean_07": (4.8, 9.6, "대각선 앞", "바벨", "바닥에서 시작하는 1회만 사용. 뒤는 무릎 위에서 시작하는 행 스쿼트 클린"),
    "squat_clean_08": (31.0, 41.6, "대각선 앞", "바벨", "앞 31초는 설명과 바벨 없이 하는 시범"),
    "squat_clean_09": (1.0, 3.9, "대각선 앞", "바벨", "실제 속도로 하는 1회만 사용. 나머지 57초는 자세를 멈추고 설명"),
    "squat_clean_10": (0.0, 4.9, "대각선 앞", "바벨", "전체 사용"),
    "squat_clean_11": (0.7, 13.6, "대각선 앞", "바벨", "20초 중 3회만 사용"),
    "squat_clean_12": (0.4, 11.4, "대각선 뒤", "바벨", "전체 사용"),
    "squat_clean_13": (4.0, 9.3, "정면", "바벨", "앞 4초는 바벨을 잡고 멈춘 자세"),
    "squat_clean_14": (0.0, 9.1, "정면", "바벨", "전체 사용. 가까이서 찍었고 몸 위에 큰 자막이 있음"),
    "squat_clean_15": (4.3, 7.95, "대각선 앞", "바벨", "틀린 자세 시범(앞)과 두 영상을 겹친 화면(뒤) 제외"),
}


def is_new_test(source):
    """짝수 번호 = 새 테스트 영상"""
    return int(source.rsplit("_", 1)[1]) % 2 == 0


NEW_TEST = sorted(s for s in NEW_SOURCES if is_new_test(s))
NEW_TRAIN = sorted(s for s in NEW_SOURCES if not is_new_test(s))


def main():
    import pandas as pd
    for d in (f1.VIDEO_DIR, f1.NPZ_DIR, f1.PROCESSED_DIR, ROOT / "results"):
        d.mkdir(parents=True, exist_ok=True)
    assert not set(NEW_SOURCES) & set(f1.SOURCES), "기존 영상과 이름이 겹치면 안 됩니다"
    assert all(f1.source_of(n) in NEW_SOURCES and e - s <= MAX_SEC for n, (s, e, *_) in NEW_CLIPS.items())
    jobs = [(name, f1.source_of(name), s, e) for name, (s, e, *_) in NEW_CLIPS.items()]
    with Pool(WORKERS) as pool:
        done = pool.map(f1.process, jobs, chunksize=1)

    rows = []
    for name, info in done:
        src = f1.source_of(name)
        if info is None:
            print(f"⚠ 저장된 좌표와 원본 영상이 모두 없음 → 건너뜀: {name}  ({NEW_SOURCES[src][0]})")
            continue
        s, e, view, tool, why = NEW_CLIPS[name]
        info["2초 조각"] = max(0, (info["프레임"] - 60) // 15 + 1)
        rows.append({"이름": name, "클래스": f1.class_of(name), "원본 영상": src,
                     "용도": "새 테스트" if is_new_test(src) else "추가 학습", "구간(초)": f"{s}~{e}",
                     "보는 방향": view, "도구": tool, **info, "구간을 정한 이유": why,
                     "채널": NEW_SOURCES[src][1], "주소": NEW_SOURCES[src][0]})
    table = pd.DataFrame(rows).round(2)
    table.to_csv(ROOT / "results" / "more_dataset_table.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(table.drop(columns=["주소", "채널", "구간을 정한 이유"]).to_string(index=False))
    # 테스트 영상의 채널이 학습 영상의 채널과 겹치는지 확인
    test = set(NEW_TEST) | set(f1.TEST_VIDEOS)
    train_channels = {channel_of(s) for s in list(f1.SOURCES) + list(NEW_SOURCES) if s not in test}
    overlap = sorted(s for s in test if channel_of(s) in train_channels)
    print(f"\n테스트 영상 {len(test)}개 중 학습 영상과 채널이 같은 것: {overlap if overlap else '없음'}")
    same = {}
    for s in list(f1.SOURCES) + list(NEW_SOURCES):
        same.setdefault(channel_of(s), []).append(s)
    print("같은 채널의 영상:", {c: v for c, v in same.items() if len(v) > 1})
    print("\n[클래스별 합계]")
    print(table.groupby(["클래스", "용도"]).agg(원본영상=("원본 영상", "nunique"), 구간=("이름", "count"),
                                           조각=("2초 조각", "sum")).to_string())


if __name__ == "__main__":
    main()
