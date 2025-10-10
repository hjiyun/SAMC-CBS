import os, re
import numpy as np

# ===== 설정 =====
RESULT_ROOT = r"C:\Users\julie\Desktop\SAMC\SAM\result2"  # rep00~rep09 폴더 상위 디렉토리
TRUE_SET = set([50,150,250,350,450,550,650,750,850,950])  # 실제 참 변수 인덱스
LOG_NAME = "final_log.txt"  # 로그 파일 이름 (혹은 Final state가 들어있는 파일)

# ===== 유틸 =====
def parse_final_state_from_log(path):
    """Final state of Master Selection List 블록 파싱해서 중복 없는 dict 반환"""
    partition_vars = {}
    in_block = False
    patt = re.compile(r"Partition\s+(\d+):.*->\s*\[(.*?)\]")
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Final state of Master Selection List"):
                in_block = True
                continue
            if in_block:
                if not line or not line.startswith("Partition"):
                    continue
                m = patt.match(line)
                if m:
                    pid = int(m.group(1))
                    vars_str = m.group(2).strip()
                    if not vars_str:
                        continue
                    vars_list = [int(v.strip()) for v in vars_str.split(",") if v.strip().isdigit()]
                    if pid not in partition_vars:
                        partition_vars[pid] = set()
                    partition_vars[pid].update(vars_list)
    return partition_vars

def metrics_for_selection(S, true_set):
    """|ξ|, |ξ∩t|, FSR(%), NSR(%) 계산"""
    S = set(S)
    p_sel = len(S)
    tp = len(S & true_set)
    fp = p_sel - tp
    fn = len(true_set - S)
    fsr = (fp / p_sel * 100.0) if p_sel > 0 else 0.0
    nsr = (fn / len(true_set) * 100.0) if len(true_set) > 0 else 0.0
    return p_sel, tp, fsr, nsr

# ===== 실행 =====
if __name__ == "__main__":
    all_results = []

    print("=== Hybrid(SAM+CBS) ZETA Summary (from Final State logs) ===\n")

    for rep in range(10):
        rep_str = f"rep{rep:02d}"
        log_path = os.path.join(RESULT_ROOT, rep_str, LOG_NAME)

        if not os.path.exists(log_path):
            print(f"⚠️ {rep_str}: 로그 파일 없음 → {log_path}")
            continue

        partition_vars = parse_final_state_from_log(log_path)
        if not partition_vars:
            print(f"⚠️ {rep_str}: Final state 블록을 찾지 못함")
            continue

        # ζ = 모든 파티션 변수들의 합집합
        zeta = set()
        for vset in partition_vars.values():
            zeta |= vset

        p_sel, tp, fsr, nsr = metrics_for_selection(zeta, TRUE_SET)
        all_results.append([rep_str, p_sel, tp, fsr, nsr])
        print(f"{rep_str}: |ξ|={p_sel}, |ξ∩t|={tp}, FSR={fsr:.2f}%, NSR={nsr:.2f}%")

    # 평균 계산
    if not all_results:
        print("\n⚠️ 유효한 결과가 없습니다.")
        raise SystemExit(0)

    arr = np.array([[r[1], r[2], r[3], r[4]] for r in all_results], dtype=float)
    mean_vals = arr.mean(axis=0)
    std_vals = arr.std(axis=0)

    print("\n=== 평균 결과 (rep00~rep09) ===")
    print(f"|ξ| 평균:   {mean_vals[0]:.2f} ± {std_vals[0]:.2f}")
    print(f"|ξ∩t| 평균: {mean_vals[1]:.2f} ± {std_vals[1]:.2f}")
    print(f"FSR 평균:  {mean_vals[2]:.2f}% ± {std_vals[2]:.2f}%")
    print(f"NSR 평균:  {mean_vals[3]:.2f}% ± {std_vals[3]:.2f}%")

    # 결과 저장
    out_path = os.path.join(RESULT_ROOT, "summary_zeta_all.tsv")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("rep\t|ξ|\t|ξ∩t|\tfsr(%)\tnsr(%)\n")
        for r in all_results:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.2f}\t{r[4]:.2f}\n")
        f.write("\n평균\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\n".format(*mean_vals))
        f.write("표준편차\t{:.2f}\t{:.2f}\t{:.2f}\t{:.2f}\n".format(*std_vals))
    print(f"\n✅ 요약 결과 저장 완료: {out_path}")
