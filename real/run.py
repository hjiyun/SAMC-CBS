# 파일명: run_hybrid_batch.py
import os
import numpy as np
import importlib
import sam_cbs7copy 

# ======== 경로 설정 ========
BASE_DIR = r"C:\Users\julie\Desktop\SAMC\real\data"   
RESULT_ROOT = r"C:\Users\julie\Desktop\SAMC\real\result2"
os.makedirs(RESULT_ROOT, exist_ok=True)

# ======== 반복 실행 함수 ========
def run_all_replicates():
    for rep in range(10):
        rep_str = f"{rep:02d}"
        x_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_x.txt")
        y_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_y.txt")
        result_dir = os.path.join(RESULT_ROOT, f"rep{rep_str}")
        os.makedirs(result_dir, exist_ok=True)

        if not (os.path.exists(x_path) and os.path.exists(y_path)):
            print(f"⚠️ 파일 누락: {x_path} 또는 {y_path}")
            continue

        print(f"\n==============================")
        print(f"▶ [실행 시작] S1_rep{rep_str}")
        print(f"   X = {x_path}")
        print(f"   Y = {y_path}")
        print(f"   결과 폴더 = {result_dir}")
        print("==============================")

        # === 모듈 재로드 (전역 변수 초기화용) ===
        importlib.reload(sam_cbs7copy)

        # === 경로 지정 ===
        sam_cbs7copy.DATA_X_PATH = x_path
        sam_cbs7copy.DATA_Y_PATH = y_path
        sam_cbs7copy.RESULT_DIR  = result_dir

        # === 실행 ===
        try:
            sam_cbs7copy.main_hybrid()
        except Exception as e:
            print(f"❌ 실행 실패 (rep={rep_str}): {e}")

        print(f"✅ [완료] S1_rep{rep_str} 결과 저장 완료\n")

# ======== 실행 ========
if __name__ == "__main__":
    run_all_replicates()
