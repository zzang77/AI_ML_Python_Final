"""
[실험용] 영상을 자르지 않고 통째로 추출 → data/processed/full_<이름>_*.npy
  '동작 구간만 잘라 쓰는 것이 왜 필요한가' 를 확인하는 비교 실험(f3)에서만 사용한다. 테스트 영상은 제외.
"""
from multiprocessing import Pool
import f1_prepare_data as f1

if __name__ == "__main__":
    names = [n for n in f1.SOURCES if n not in f1.TEST_VIDEOS]      # 저장된 좌표(full_*.npz)가 있으면 영상 없이 실행됨
    with Pool(4) as pool:
        for name, info in pool.map(f1.process, [(f"full_{n}", n, 0.0, None) for n in names], chunksize=1):
            print(name, info)
