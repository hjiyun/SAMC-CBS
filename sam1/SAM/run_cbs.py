# 파일명: HybridCBS_batch.py

import os
import numpy as np
from HybridCBS import HybridCBS  # 기존 클래스 그대로 사용

# ======== 설정 ========
BASE_DIR = r"C:\Users\julie\Desktop\sam\SAM\scenario_data"
RESULT_DIR = r"C:\Users\julie\Desktop\sam\SAM\result"
os.makedirs(RESULT_DIR, exist_ok=True)

def run_all_scenarios():
    results_summary = []

    for rep in range(10):
        rep_str = f"{rep:02d}"
        x_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_x.txt")
        y_path = os.path.join(BASE_DIR, f"S1_rep{rep_str}_y.txt")

        print(f"\n=== [실행 중] S1_rep{rep_str} ===")
        if not os.path.exists(x_path) or not os.path.exists(y_path):
            print(f"⚠️ 파일 없음: {x_path} 또는 {y_path}")
            continue

        # ----- 데이터 로드 -----
        X = np.loadtxt(x_path)
        y = np.loadtxt(y_path)

        # ----- 모델 초기화 -----
        model = HybridCBS(
            X, y,
            phi=0.9,
            cbs_phi=0.5,
            shrinkage_lambda=0.1,
            prior_inclusion_prob=10 / X.shape[1],
            H_gamma=1.0,
            nu=3,
            lamb=1.0
        )

        # ----- MCMC 실행 -----
        result = model.run_mcmc(
            n_iterations=1000,
            burn_in=200,
            thin=10,
        )

        samples = result["samples"]
        acc_rate = result["acceptance_rate"]

        # ----- MAP 모델 -----
        if samples:
            log_posteriors = [model.log_posterior_probability(g) for g in samples]
            map_idx = int(np.argmax(log_posteriors))
            map_gamma = samples[map_idx]
            selected_vars = np.where(map_gamma == 1)[0]
        else:
            selected_vars = np.array([], dtype=int)
            map_idx = -1

        # ----- 결과 요약 -----
        summary = {
            "rep": rep_str,
            "n_samples": len(samples),
            "acceptance_rate": acc_rate,
            "selected_vars": selected_vars.tolist(),
            "n_selected": len(selected_vars),
        }
        results_summary.append(summary)

        # ----- 결과 저장 -----
        save_path = os.path.join(RESULT_DIR, f"S1_rep{rep_str}_HybridCBS_result.txt")
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(f"=== HybridCBS Result: S1_rep{rep_str} ===\n")
            f.write(f"총 샘플 수: {len(samples)}\n")
            f.write(f"수용률(acceptance rate): {acc_rate:.3f}\n\n")
            f.write(f"MAP 모델 선택 변수 ({len(selected_vars)}개):\n")
            f.write(", ".join(map(str, selected_vars)) + "\n")

        print(f"✅ S1_rep{rep_str} 완료 — 선택 변수 {len(selected_vars)}개, 저장: {save_path}")

    # ----- 전체 요약 저장 -----
    summary_path = os.path.join(RESULT_DIR, "S1_HybridCBS_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=== HybridCBS Summary for S1 (10 runs) ===\n\n")
        for s in results_summary:
            f.write(
                f"[rep{s['rep']}] "
                f"accept_rate={s['acceptance_rate']:.3f}, "
                f"n_selected={s['n_selected']}, "
                f"selected_vars={s['selected_vars']}\n"
            )
    print(f"\n📁 전체 요약 저장 완료 → {summary_path}")

if __name__ == "__main__":
    run_all_scenarios()
