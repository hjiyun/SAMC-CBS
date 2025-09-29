import numpy as np
import random
import math
import os
import sys
from contextlib import contextmanager

# ===== 경로 설정 =====
DATA_Y_PATH = "C:/Users/julie/Desktop/sam/SAM/sam1_y.txt"
DATA_X_PATH = "C:/Users/julie/Desktop/sam/SAM/sam1_x.txt"
RESULT_DIR  = "C:/Users/julie/Desktop/sam/result"

# ===== 외부 모듈 =====
import cost
import Fdr
import lib
import metropini2
import metmove2
import samcfunction
from HybridCBS import HybridCBS

# ===== 전역 (C 코드 이름 유지) =====
DataNum = DataP = 0
stepscale = total_iteration = warm = savestep = 0
lowE = maxE = 0
scale = 1.0
rho = temperature = 1.0
bestx = None
sze = 0
modsave = None
maxpredictor = maxvar = 0
refden = None
bestvalue = 0
fsave = None
accept_loc = total_loc = 0
DataX = DataY = None
cor = None
PenaltyC = 0
lambda_param = 0.01
a = b = 1
vn = 0

# FDR
WARM = 1
samsize = 10000
Stepscale = 30
GRID = 2
eps = 0.001
Rho = 0.001
Q2 = None

# CV
trainNum = testNum = kd = 0
LDataP = 0
LDataX = None

# ------------------------------------------------------------------------------

def get_result_path(filename):
    result_dir = RESULT_DIR
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    return os.path.join(result_dir, filename)

def load_real_data():
    global LDataP, DataNum, LDataX, DataY
    print("Loading data files...")
    try:
        DataY = np.loadtxt(DATA_Y_PATH)
        DataNum = len(DataY)
        DataY = DataY - np.mean(DataY)

        LDataX = np.loadtxt(DATA_X_PATH)
        if LDataX.shape[0] != DataNum:
            LDataX = LDataX.T

        LDataX = LDataX - np.mean(LDataX, axis=0)
        DataNum, LDataP = LDataX.shape
        print(f"Data loaded: {DataNum} samples x {LDataP} features")
        return True
    except Exception as e:
        print(f"Error loading data: {e}")
        return False

def initialize_all_globals():
    global DataNum, DataP, DataX, DataY, maxpredictor, maxvar, vn
    global lambda_param, a, b, cor, bestx, bestvalue, refden
    global GRID, samsize, Rho, Q2, trainNum, testNum
    cost.DataP = DataP;    cost.DataNum = DataNum;     cost.DataX = DataX;      cost.DataY = DataY
    cost.lambda_param = lambda_param; cost.a = a;      cost.b = b;              cost.vn = vn
    Fdr.DataP = DataP;     Fdr.DataNum = DataNum;      Fdr.DataX = DataX;       Fdr.DataY = DataY
    Fdr.maxpredictor = maxpredictor;  Fdr.GRID = GRID; Fdr.samsize = samsize;   Fdr.Rho = Rho
    Fdr.trainNum = trainNum; Fdr.testNum = testNum;    Fdr.get_result_path = get_result_path
    metropini2.DataP = DataP; metropini2.maxpredictor = maxpredictor
    metropini2.bestx = bestx; metropini2.bestvalue = bestvalue
    metropini2.cor = cor;  metropini2.temperature = temperature
    metmove2.DataP = DataP; metmove2.maxpredictor = maxpredictor; metmove2.maxvar = maxvar
    metmove2.bestx = bestx; metmove2.bestvalue = bestvalue; metmove2.fsave = fsave
    metmove2.modsave = modsave; metmove2.accept_loc = accept_loc; metmove2.total_loc = total_loc
    metmove2.cor = cor;  metmove2.temperature = temperature; metmove2.refden = refden
    metmove2.sze = sze; metmove2.lowE = lowE; metmove2.maxE = maxE; metmove2.scale = scale
    samcfunction.DataP = DataP; samcfunction.DataNum = DataNum; samcfunction.DataX = DataX
    samcfunction.DataY = DataY; samcfunction.stepscale = stepscale; samcfunction.total_iteration = total_iteration
    samcfunction.warm = warm;  samcfunction.savestep = savestep;   samcfunction.maxpredictor = maxpredictor
    samcfunction.maxvar = maxvar; samcfunction.vn = vn;            samcfunction.bestx = bestx
    samcfunction.bestvalue = bestvalue; samcfunction.modsave = modsave; samcfunction.fsave = fsave
    samcfunction.refden = refden; samcfunction.accept_loc = accept_loc; samcfunction.total_loc = total_loc
    samcfunction.cor = cor; samcfunction.sze = sze; samcfunction.lowE = lowE; samcfunction.maxE = maxE
    samcfunction.scale = scale; samcfunction.rho = rho; samcfunction.get_result_path = get_result_path

@contextmanager
def suppress_stdout():
    old = sys.stdout
    try:
        sys.stdout = open(os.devnull, 'w')
        yield
    finally:
        try:
            sys.stdout.close()
        finally:
            sys.stdout = old

# ======================================================================
# 메인: 파티션별 10회 시도 → PIP 평균 점수 최고 시도 채택
# 최종 단계: SAM(+FDR)로 재평가 후 Q2 < Qpoint2 기준으로 최종 선택
# ======================================================================
def main_hybrid():
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, maxpredictor
    global total_iteration, stepscale, warm, savestep, maxvar, vn
    global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue

    if not load_real_data():
        return

    with open(get_result_path("Select_hybrid.log"), "w") as f:
        f.write("")

    # --- 파라미터 ---
    partnumber = 10
    Qpoint1 = 0.5   # Stage1: SAM은 Q2 < Qpoint1, CBS/SSVS는 PIP > Qpoint1
    Qpoint2 = 0.3   # 최종: SAM Q2 < Qpoint2
    mcmc_iterations_stage1 = 2000
    mcmc_burn_in_stage1 = 1000
    N_TRIALS = 1

    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    print(f"Running with {partnumber} partitions, approx. {datapcad} vars per partition")

    def run_one_trial(parti, partition_DataX, partition_indices):
        """한 번의 trial 실행 → (선택 전역인덱스 리스트, 파티션 PIP 배열, 점수, 사용 방법)"""
        global DataP, DataX, maxpredictor, maxvar, vn, bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue
        global total_iteration, stepscale, warm, savestep

        r = random.random()

        # ---------- SAM (50%) ----------
        if r < 0.5:
            method = "SAM"
            sam_X = np.c_[np.ones(DataNum), partition_DataX]

            DataP = sam_X.shape[1]
            DataX = sam_X
            total_iteration = 400 * DataP
            stepscale = 30
            warm = 50 * DataP
            savestep = max(1, DataP // 2)
            maxpredictor = min(45, DataP)
            maxvar = maxpredictor
            vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0

            bestx = np.zeros(DataP, dtype=int)
            cor = np.zeros(DataP)
            modsave = np.zeros((maxvar + 1, DataP), dtype=int)
            fsave = np.full(maxvar + 1, 1e200)
            accept_loc = total_loc = 0.0
            bestvalue = 1e200

            initialize_all_globals()
            with suppress_stdout():
                samcfunction.samc(parti, 1.0, 5)
                Fdr.FDR(parti)

            Q2_sam = np.asarray(Fdr.Q2)[1:]
            pips_sam = None
            if hasattr(Fdr, "datap") and Fdr.datap is not None:
                pips_sam = np.asarray(Fdr.datap)[1:]

            selected_loc = np.where(Q2_sam < Qpoint1)[0]
            selected_global = partition_indices[selected_loc]

            # 점수 = 선택된 변수들의 PIP 평균 (없으면 파티션 내 최대 PIP, PIP 없으면 0)
            if pips_sam is not None and pips_sam.size == Q2_sam.size:
                score = float(np.mean(pips_sam[selected_loc])) if selected_loc.size > 0 else float(np.max(pips_sam))
            else:
                score = 0.0

            return selected_global.tolist(), pips_sam, score, method

        # ---------- CBS (40%) ----------
        elif r < 0.9:
            method = "CBS"
            cbs = HybridCBS(X=partition_DataX, y=DataY, phi=1.0)
            res = cbs.run_mcmc(mcmc_iterations_stage1, mcmc_burn_in_stage1)
            pips = cbs.get_inclusion_probabilities(res['samples'])
            selected_loc = np.where(pips > Qpoint1)[0]
            selected_global = partition_indices[selected_loc]
            score = float(np.mean(pips[selected_loc])) if selected_loc.size > 0 else float(np.max(pips))
            return selected_global.tolist(), pips, score, method

        # ---------- SSVS (10%) ----------
        else:
            method = "SSVS"
            ssvs = HybridCBS(X=partition_DataX, y=DataY, phi=0.0)
            res = ssvs.run_mcmc(mcmc_iterations_stage1, mcmc_burn_in_stage1)
            pips = ssvs.get_inclusion_probabilities(res['samples'])
            selected_loc = np.where(pips > Qpoint1)[0]
            selected_global = partition_indices[selected_loc]
            score = float(np.mean(pips[selected_loc])) if selected_loc.size > 0 else float(np.max(pips))
            return selected_global.tolist(), pips, score, method

    # ---------------- Stage 1: 파티션별 10회 시도 후 최고 결과 채택 ----------------
    selectid = []

    for parti in range(1, partnumber + 1):
        print(f"\n=== Processing Partition {parti}/{partnumber} ===")
        partition_indices = np.arange((parti - 1) * datapcad, min(parti * datapcad, LDataP))
        partition_DataX = LDataX[:, partition_indices]

        best_score = -1.0
        best_selected_global = []
        best_pips = None
        best_method = None

        for _ in range(1, N_TRIALS + 1):
            selected_global, pips_arr, score, method = run_one_trial(parti, partition_DataX, partition_indices)
            if score > best_score:
                best_score = score
                best_selected_global = selected_global
                best_pips = pips_arr
                best_method = method

        if len(best_selected_global) == 0:
            print(f"  -> Method chosen: {best_method} (선택 0개)")
        else:
            print(f"  -> Method chosen: {best_method}")
            if best_pips is not None:
                loc_of = {int(idx): pos for pos, idx in enumerate(partition_indices)}
                print("  -> Selected variables with PIP (index -> PIP):")
                for gidx in sorted(best_selected_global):
                    loc = loc_of.get(int(gidx), None)
                    if loc is not None and 0 <= loc < len(best_pips):
                        print(f"     {int(gidx)} -> {float(best_pips[loc]):.6f}")
                    else:
                        print(f"     {int(gidx)} -> (PIP 확인 불가)")
        selectid.extend(best_selected_global)

    selectid = sorted(list(set(selectid)))
    print(f"\n--- Stage 1 Complete: {len(selectid)} unique variables selected ---")
    if not selectid:
        print("No variables selected in Stage 1. Halting.")
        return

    # ---------------- Stage 2(최종): SAM(+FDR)로 재평가 ----------------
    print(f"\n=== Final Analysis on {len(selectid)} variables using SAM + FDR ===")
    DataX_final = LDataX[:, selectid]

    # SAM용 절편 추가
    final_X = np.c_[np.ones(DataNum), DataX_final]

    # SAM 전역/파라미터 세팅
    DataP = final_X.shape[1]
    DataX = final_X
    total_iteration = 600 * DataP          # 최종은 조금 더 길게(원하시면 조정)
    stepscale = 30
    warm = 60 * DataP
    savestep = max(1, DataP // 2)
    maxpredictor = min(45, DataP)
    maxvar = maxpredictor
    vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0

    bestx = np.zeros(DataP, dtype=int)
    cor = np.zeros(DataP)
    modsave = np.zeros((maxvar + 1, DataP), dtype=int)
    fsave = np.full(maxvar + 1, 1e200)
    accept_loc = total_loc = 0.0
    bestvalue = 1e200

    initialize_all_globals()

    # 파트 번호는 Stage1과 겹치지 않도록 큰 수 사용
    FINAL_PART_ID = 999
    with suppress_stdout():
        samcfunction.samc(FINAL_PART_ID, 1.0, 5)
        Fdr.FDR(FINAL_PART_ID)

    # 절편 제외
    Q2_final = np.asarray(Fdr.Q2)[1:]

    # 최종 선택: Q2 < Qpoint2
    final_selected_mask = Q2_final < Qpoint2
    final_vars = [selectid[i] for i in np.where(final_selected_mask)[0]]

    # --- 최종 출력: 변수 번호만 ---
    if len(final_vars) == 0:
        print("")
    else:
        print(", ".join(map(str, sorted(final_vars))))

    # 파일 저장
    with open(get_result_path("final_selected_variables.txt"), "w") as f:
        f.write("=== SAM + FDR Final Results ===\n")
        f.write(f"Stage 1 Threshold (Qpoint1): {Qpoint1}\n")
        f.write(f"Stage 2 Threshold (Qpoint2, Q-value): {Qpoint2}\n")
        f.write(f"Total variables selected: {len(final_vars)}\n\n")
        f.write("Selected Variable Indices:\n")
        f.write(", ".join(map(str, sorted(final_vars))))

if __name__ == "__main__":
    main_hybrid()
