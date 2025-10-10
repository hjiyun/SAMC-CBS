import os
import sys
import importlib

# === 경로 설정 ===
BASE_DIR = r"C:\Users\julie\Desktop\sam\SAM\data"
RESULT_ROOT = r"C:\Users\julie\Desktop\sam\SAM\result2"
SCRIPT_PATH = r"C:\Users\julie\Desktop\sam\SAM\sam_cbs7copy.py"


class Tee:
    """콘솔 + 파일 동시에 출력"""
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def run_all_replicates():
    # 모듈명 추출
    module_name = os.path.splitext(os.path.basename(SCRIPT_PATH))[0]
    sam_mod = importlib.import_module(module_name)

    for rep in range(10):
        rep_str = f"{rep:02d}"
        x_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_x.txt")
        y_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_y.txt")
        result_dir = os.path.join(RESULT_ROOT, f"rep{rep_str}")
        os.makedirs(result_dir, exist_ok=True)

        if not (os.path.exists(x_path) and os.path.exists(y_path)):
            print(f"⚠️ 파일 누락: {x_path} 또는 {y_path}")
            continue

        print("\n" + "=" * 60)
        print(f"========== S1_rep{rep_str} ==========")
        print(f"   X = {x_path}")
        print(f"   Y = {y_path}")
        print(f"   결과 폴더 = {result_dir}")
        print("=" * 60)

        importlib.reload(sam_mod)

        sam_mod.DATA_X_PATH = x_path
        sam_mod.DATA_Y_PATH = y_path
        sam_mod.RESULT_DIR = result_dir

        log_path = os.path.join(result_dir, "final_log.txt")
        with open(log_path, "w", encoding="utf-8") as f_log:
            tee = Tee(sys.stdout, f_log)
            old_stdout = sys.stdout
            sys.stdout = tee
            try:
                sam_mod.main_hybrid()
            except Exception as e:
                print(f"❌ 실행 실패 (rep={rep_str}): {e}")
            finally:
                sys.stdout = old_stdout

        print(f"✅ [완료] S1_rep{rep_str} → 로그 저장됨: {log_path}")


if __name__ == "__main__":
    run_all_replicates()
