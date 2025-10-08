import os, re, pandas as pd

# ======== 경로 설정 ========
RESULT_BASE = r"C:\Users\julie\Desktop\SAMC\SAM\result_batch"

# ======== 실제 참 변수 ========
TRUE_IDX = {50,150,250,350,450,550,650,750,850,950}

# ======== 함수 정의 ========
def extract_selected_vars(result_file):
    selected = []
    if not os.path.exists(result_file):
        print(f"⚠️ 결과 파일 없음: {result_file}")
        return selected
    with open(result_file, "r", encoding="utf-8") as f:
        for line in f:
            match = re.findall(r"Variable\s+(\d+)", line)
            if match:
                selected.extend(map(int, match))
    return selected

def evaluate_selection(selected, true_set):
    selected_set = set(selected)
    if not selected_set:
        return (0, 0, 0.0, 100.0)
    inter = selected_set & true_set
    xi = len(selected_set)
    inter_size = len(inter)
    fsr = 100.0 * (xi - inter_size) / xi
    nsr = 100.0 * (len(true_set) - inter_size) / len(true_set)
    return (xi, inter_size, fsr, nsr)

def main():
    results = []
    for rep in range(10):
        rep_str = f"S1_rep{rep:02d}"
        file_path = os.path.join(RESULT_BASE, rep_str, "final_selected_variables.txt")
        selected = extract_selected_vars(file_path)
        xi, inter, fsr, nsr = evaluate_selection(selected, TRUE_IDX)
        results.append({
            "Rep": rep_str,
            "|ξ|": xi,
            "|ξ∩t|": inter,
            "FSR(%)": round(fsr, 2),
            "NSR(%)": round(nsr, 2)
        })

    df = pd.DataFrame(results)
    avg_row = {
        "Rep": "Average",
        "|ξ|": df["|ξ|"].mean(),
        "|ξ∩t|": df["|ξ∩t|"].mean(),
        "FSR(%)": df["FSR(%)"].mean(),
        "NSR(%)": df["NSR(%)"].mean()
    }
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    print("\n=== SAM Variable Selection Summary (10 reps) ===\n")
    print(df.to_string(index=False))

    out_path = os.path.join(RESULT_BASE, "S1_summary_table.txt")
    df.to_csv(out_path, sep="\t", index=False)
    print(f"\n✅ 요약 결과 저장됨: {out_path}")

if __name__ == "__main__":
    main()
