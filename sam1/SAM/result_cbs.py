# 파일명: evaluate_cbs_table_map_batch.py
# 목적: 여러 rep 결과(S1_rep00~09)를 읽어 MAP 변수 평가표 생성 (평균 ± SD 형식)
# 출력: metrics_cbs_map_table.tsv

import os
import re
import numpy as np

# ======== 설정 ========
RESULT_DIR  = r"C:\Users\julie\Desktop\sam\SAM\result"
TRUE_SET    = {50,150,250,350,450,550,650,750,850,950}
METHOD_NAME = "HybridCBS-MAP"
OUT_TABLE   = os.path.join(RESULT_DIR, "metrics_cbs_map_table.tsv")


# ==== 유틸 ====
def _parse_selected_vars(file_path):
    """HybridCBS_result.txt 파일에서 선택 변수 리스트 추출"""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    match = re.search(r"MAP 모델 선택 변수.*?:\s*\n([\d,\s]+)", text)
    if not match:
        return []
    nums = re.findall(r"\d+", match.group(1))
    return [int(n) for n in nums]


def _metrics(selected, true_set):
    S = set(selected)
    T = set(true_set)
    tp = len(S & T)
    fp = len(S - T)
    fn = len(T - S)
    fsr = 100.0 * (fp / len(S)) if len(S) > 0 else 0.0
    nsr = 100.0 * (fn / len(T)) if len(T) > 0 else 0.0
    return {"sel_cnt": len(S), "tp_cnt": tp, "fsr": fsr, "nsr": nsr}


def _print_table(results):
    print("\nRep   |ξ| |ξ∩t|   fsr(%)   nsr(%)")
    print("-"*45)
    for r in results:
        print(f"{r['rep']:>3}   {r['sel_cnt']:>4} {r['tp_cnt']:>4} "
              f"{r['fsr']:>7.2f} {r['nsr']:>7.2f}")
    print("-"*45)

    # 평균 및 표준편차 계산
    keys = ["sel_cnt", "tp_cnt", "fsr", "nsr"]
    avg = {k: np.mean([r[k] for r in results]) for k in keys}
    sd  = {k: np.std([r[k] for r in results], ddof=1) for k in keys}

    # 평균 ± SD 출력
    print("avg ± sd")
    print(f"      {avg['sel_cnt']:.1f}±{sd['sel_cnt']:.1f} "
          f"{avg['tp_cnt']:.1f}±{sd['tp_cnt']:.1f} "
          f"{avg['fsr']:.2f}±{sd['fsr']:.2f} "
          f"{avg['nsr']:.2f}±{sd['nsr']:.2f}")

    return avg, sd


def _save_tsv(results, path, avg, sd):
    with open(path, "w", encoding="utf-8") as f:
        f.write("Method\tRep\t|xi|\t|xi∩t|\tfsr(%)\tnsr(%)\n")
        for r in results:
            f.write(f"{METHOD_NAME}\t{r['rep']}\t{r['sel_cnt']}\t{r['tp_cnt']}\t"
                    f"{r['fsr']:.2f}\t{r['nsr']:.2f}\n")

        # 평균 ± SD 행 추가
        f.write(f"{METHOD_NAME}"
                f"{avg['sel_cnt']:.1f}({sd['sel_cnt']:.1f})\t"
                f"{avg['tp_cnt']:.1f}({sd['tp_cnt']:.1f})\t"
                f"{avg['fsr']:.2f}({sd['fsr']:.2f})\t"
                f"{avg['nsr']:.2f}({sd['nsr']:.2f})\n")


def main():
    results = []
    for rep in range(10):
        rep_str = f"{rep:02d}"
        file_path = os.path.join(RESULT_DIR, f"S1_rep{rep_str}_HybridCBS_result.txt")
        if not os.path.exists(file_path):
            print(f"⚠️ 파일 없음: {file_path}")
            continue

        selected_vars = _parse_selected_vars(file_path)
        m = _metrics(selected_vars, TRUE_SET)
        m["rep"] = rep_str
        results.append(m)

    if not results:
        print("⚠️ 평가할 결과 파일이 없습니다.")
        return

    avg, sd = _print_table(results)
    _save_tsv(results, OUT_TABLE, avg, sd)
    print(f"\n✅ 저장 완료: {OUT_TABLE}")


if __name__ == "__main__":
    main()
