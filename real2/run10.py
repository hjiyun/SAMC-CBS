import os
import numpy as np
import random
import shutil
from main import main, ensure_result_dir, get_result_path, load_real_data

# ======== 경로 설정 ========
BASE_DIR = r"C:\Users\julie\Desktop\SAMC\SAM\data"
RESULT_BASE = r"C:\Users\julie\Desktop\SAMC\SAM\result_batch"

def run_samc_for_rep(rep):
    """하나의 rep 데이터로 SAMC 실행"""
    rep_str = f"{rep:02d}"
    x_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_x.txt")
    y_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_y.txt")

    if not os.path.exists(x_path) or not os.path.exists(y_path):
        print(f"데이터 없음: {x_path} 또는 {y_path}")
        return

    # 개별 결과 폴더
    result_dir = os.path.join(RESULT_BASE, f"S1_rep{rep_str}")
    os.makedirs(result_dir, exist_ok=True)

    # --- (✅ 중요) 랜덤 시드 변경 ---
    seed = np.random.randint(0, 2**31 - 1)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 로그 출력
    print("=" * 80)
    print(f"실행 중: S1_rep{rep_str} (Seed = {seed})")
    print("=" * 80)

    os.environ["SAMC_RESULT_DIR"] = result_dir

    try:
        main(x_path, y_path)
    except Exception as e:
        print(f"오류 발생 (rep={rep_str}): {e}")

    print(f"✅ 완료: 결과가 {result_dir}에 저장되었습니다.\n")

def main_batch():
    """S1_rep00~09 전체 실행"""
    os.makedirs(RESULT_BASE, exist_ok=True)
    for rep in range(10):
        run_samc_for_rep(rep)
    print("\n 전체 10회 실행 완료")
    print(f"결과는 {RESULT_BASE}에 저장되었습니다.")

if __name__ == "__main__":
    main_batch()
