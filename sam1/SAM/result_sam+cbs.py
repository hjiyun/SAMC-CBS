# 파일명: summarize_hybrid_allreps.py
import os
import re
import numpy as np

# ===== 경로 설정 =====
RESULT_ROOT = r"C:\Users\julie\Desktop\sam\SAM\result2"

# 참(true) 변수 집합
TRUE_SET = set([50,150,250,350,450,550,650,750,850,950])

# ===== 파서 함수 =====
def parse_master_selection_block(text):
    """ 'Current State of Master Selection List' 블록을 읽어서 dict 반환 """
    pattern = r"Partition\s+(\d+):\s+\d+\s+vars\s*->\s*\[(.*?)\]"
    entries = re.findall(pattern, text)
    partition_vars = {}
    for pid, vars_str in entries:
        pid = int(pid)
        var_list = []
        for v in vars_str.split(","):
            v = v.strip()
            if v.isdigit():
                var_list.append(int(v))
        # 같은 파티션 중복 시 merge
        if pid not in partition_vars:
            partition_vars[pid] = set()
        partition_vars[pid].update(var_list)
    return partition_vars

def metrics_for_selection(S, true_set):
    """ FSR / NSR 계산 """
    S = set(S)
    p_sel = len(S)
    tp = len(S & true_set)
    fp = p_sel - tp
    fn = len(true_set - S)
    fsr = (fp / p_sel * 100) if p_sel > 0 else 0.0
    nsr = (fn / len(true_set) * 100) if len(true_set) > 0 else 0.0
    return p_sel, tp, fsr, nsr

# ===== 실행 =====
results = []

for rep in range(10):
    rep_str = f"rep{rep:02d}"
    log_path = os.path.join(RESULT_ROOT, rep_str, "final_log.txt")

    if not os.path.exists(log_path):
        print(f"⚠️ {rep_str}: 로그 파일 없음 → {log_path}")
        continue

    with open(log_path, "r", encoding="utf-8") as f:
        text = f.read()

    # "Current State of Master Selection List" 블록 추출
    m = re.search(r"--- Current State of Master Selection List.*?(?=\n--- Stage 1|$)", text, re.DOTALL)
    if not m:
        print(f"⚠️ {rep_str}: 블록 없음 (Stage 2 전 상태 미포함)")
        continue

    block = m.group(0)
    partitions = parse_master_selection_block(block)
    if not partitions:
        print(f"⚠️ {rep_str}: 파티션 정보 없음")
        continue

    # 중복 제거 후 전체 ζ 집합
    zeta = set().union(*partitions.values())

    p_sel, tp, fsr, nsr = metrics_for_selection(zeta, TRUE_SET)
    results.append((rep_str, p_sel, tp, fsr, nsr))
    print(f"{rep_str}: |ξ|={p_sel}, |ξ∩t|={tp}, FSR={fsr:.2f}%, NSR={nsr:.2f}%")

# ===== 평균 계산 =====
if results:
    arr = np.array([[r[1], r[2], r[3], r[4]] for r in results], dtype=float)
    mean_vals = arr.mean(axis=0)
    std_vals = arr.std(axis=0)

    print("\n=== 평균 결과 (rep00~rep09) ===")
    print(f"|ξ| 평균:   {mean_vals[0]:.2f} ± {std_vals[0]:.2f}")
    print(f"|ξ∩t| 평균: {mean_vals[1]:.2f} ± {std_vals[1]:.2f}")
    print(f"FSR 평균:  {mean_vals[2]:.2f}% ± {std_vals[2]:.2f}%")
    print(f"NSR 평균:  {mean_vals[3]:.2f}% ± {std_vals[3]:.2f}%")

    out_path = os.path.join(RESULT_ROOT, "summary_hybrid_allreps.tsv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("rep\t|ξ|\t|ξ∩t|\tFSR(%)\tNSR(%)\n")
        for r in results:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.2f}\t{r[4]:.2f}\n")
        f.write("\n평균\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\n".format(*mean_vals))
        f.write("표준편차\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\n".format(*std_vals))
    print(f"\n✅ 결과 저장 완료: {out_path}")
else:
    print("\n⚠️ 유효한 결과가 없습니다.")
