# 파일명: main_hybrid_logit.py
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import random
import math
import time
import sys
from contextlib import contextmanager

# ===== 경로 설정 =====
DATA_Y_PATH = r"C:/Users/julie/Desktop/SAMC/SAMcbs/data/y_lo.txt"
DATA_X_PATH = r"C:/Users/julie/Desktop/SAMC/SAMcbs/data/X_lo.txt"
RESULT_DIR = r"C:/Users/julie/Desktop/SAMC/SAMcbs/result_hybrid"

# ===== 외부 모듈 =====
import cost
import Fdr
import lib
import metropini2
import metmove2
import samcfunction
from cbs_logit import HybridCBSLogitFinal

# ===== 전역 변수 =====
DataNum = DataP = 0
stepscale = total_iteration = warm = savestep = 0
lowE = maxE = 0
scale = 1.0
rho = 0.3
temperature = 1.0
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
Stepscale = 100
GRID = 2
eps = 0.001
Rho = 0.0001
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

def load_logistic_data():
    """로지스틱 회귀 데이터 로드"""
    global LDataP, DataNum, LDataX, DataY
    
    print("Loading logistic regression data...")
    try:
        # Binary response (0/1)
        DataY = np.loadtxt(DATA_Y_PATH)
        DataNum = len(DataY)
        
        # 로지스틱은 중심화 하지 않음!
        if not np.all(np.isin(DataY, [0., 1.])):
            DataY = (DataY > 0.5).astype(float)
        
        print(f"Response: 0={np.sum(DataY==0)}, 1={np.sum(DataY==1)}")
        
        # Design matrix - 표준화만
        LDataX = np.loadtxt(DATA_X_PATH)
        if LDataX.shape[0] != DataNum:
            LDataX = LDataX.T
        
        # 표준화
        LDataX = (LDataX - LDataX.mean(axis=0)) / (LDataX.std(axis=0) + 1e-10)
        LDataX[:, np.isnan(LDataX).any(axis=0)] = 0.0
        
        DataNum, LDataP = LDataX.shape
        print(f"Data loaded: {DataNum} samples x {LDataP} features")
        return True
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return False

def initialize_all_globals():
    """모든 모듈의 전역 변수 초기화"""
    global DataNum, DataP, DataX, DataY, maxpredictor, maxvar, vn
    global lambda_param, a, b, cor, bestx, bestvalue, refden
    global GRID, samsize, Rho, Q2, trainNum, testNum
    
    cost.DataP = DataP
    cost.DataNum = DataNum
    cost.DataX = DataX
    cost.DataY = DataY
    cost.lambda_param = lambda_param
    cost.a = a
    cost.b = b
    cost.vn = vn
    
    Fdr.DataP = DataP
    Fdr.DataNum = DataNum
    Fdr.DataX = DataX
    Fdr.DataY = DataY
    Fdr.maxpredictor = maxpredictor
    Fdr.GRID = GRID
    Fdr.samsize = samsize
    Fdr.Rho = Rho
    Fdr.trainNum = trainNum
    Fdr.testNum = testNum
    Fdr.get_result_path = get_result_path
    
    metropini2.DataP = DataP
    metropini2.maxpredictor = maxpredictor
    metropini2.bestx = bestx
    metropini2.bestvalue = bestvalue
    metropini2.cor = cor
    metropini2.temperature = temperature
    
    metmove2.DataP = DataP
    metmove2.maxpredictor = maxpredictor
    metmove2.maxvar = maxvar
    metmove2.bestx = bestx
    metmove2.bestvalue = bestvalue
    metmove2.fsave = fsave
    metmove2.modsave = modsave
    metmove2.accept_loc = accept_loc
    metmove2.total_loc = total_loc
    metmove2.cor = cor
    metmove2.temperature = temperature
    metmove2.refden = refden
    metmove2.sze = sze
    metmove2.lowE = lowE
    metmove2.maxE = maxE
    metmove2.scale = scale
    
    samcfunction.DataP = DataP
    samcfunction.DataNum = DataNum
    samcfunction.DataX = DataX
    samcfunction.DataY = DataY
    samcfunction.stepscale = stepscale
    samcfunction.total_iteration = total_iteration
    samcfunction.warm = warm
    samcfunction.savestep = savestep
    samcfunction.maxpredictor = maxpredictor
    samcfunction.maxvar = maxvar
    samcfunction.vn = vn
    samcfunction.bestx = bestx
    samcfunction.bestvalue = bestvalue
    samcfunction.modsave = modsave
    samcfunction.fsave = fsave
    samcfunction.refden = refden
    samcfunction.accept_loc = accept_loc
    samcfunction.total_loc = total_loc
    samcfunction.cor = cor
    samcfunction.sze = sze
    samcfunction.lowE = lowE
    samcfunction.maxE = maxE
    samcfunction.scale = scale
    samcfunction.rho = rho
    samcfunction.get_result_path = get_result_path

@contextmanager
def suppress_stdout():
    """출력 억제"""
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
# Main: Hybrid CBS+SAM+SSVS for Logistic Regression
# ======================================================================
def main_hybrid_logit():
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, maxpredictor
    global total_iteration, stepscale, warm, savestep, maxvar, vn
    global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue
    
    print("=" * 80)
    print("Hybrid CBS+SAM+SSVS for Logistic Regression")
    print("=" * 80)
    
    if not load_logistic_data():
        return
    
    # True 변수 로드 (있다면)
    try:
        true_idx = np.loadtxt(
            r"C:/Users/julie/Desktop/SAMC/SAM_logit/data/true_signal_indices_lo.txt",
            dtype=int
        ) - 1  # 0-based
        print(f"True variables: {len(true_idx)} loaded")
    except:
        true_idx = np.array([])
        print("No true variable indices found")
    
    with open(get_result_path("Select_hybrid.log"), "w") as f:
        f.write("")
    
    # --- 파라미터 ---
    partnumber = 10
    Qpoint1_stage1 = 0.35  # Stage 1 threshold
    Qpoint2_stage2 = 0.40  # Stage 2 threshold
    
    mcmc_iterations_stage1 = 5000  # CBS/SSVS iteration
    mcmc_burn_in_stage1 = 2000
    
    OUTER_REPEATS = 100  # Turn 횟수
    EPS = 1e-9
    
    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    print(f"Running with {partnumber} partitions, approx. {datapcad} vars per partition\n")
    
    # --- Helper functions ---
    def pip_strength(pips, selected_idx):
        """PIP 기반 강도"""
        if pips is None or selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        p = pips[idx]
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(np.sum(np.log(p / (1 - p))))
    
    def fdr_strength(q2, selected_idx):
        """FDR 기반 강도"""
        if q2 is None or selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        return float(np.sum(1.0 - q2[idx]))
    
    def logistic_cv_strength(X_part, y, selected_idx):
        """로지스틱 회귀 CV 강도"""
        try:
            from scipy.special import expit
            idx = np.asarray(selected_idx, dtype=int)
            if idx.size == 0:
                return float("-inf")
            
            X_sel = X_part[:, idx]
            n = X_sel.shape[0]
            if n < 10:
                return float("-inf")
            
            # Holdout split
            test_n = n // 3
            train_n = n - test_n
            perm = np.random.permutation(n)
            tr, te = perm[:train_n], perm[train_n:]
            
            Xtr = np.c_[np.ones(train_n), X_sel[tr]]
            ytr = y[tr]
            Xte = np.c_[np.ones(test_n), X_sel[te]]
            yte = y[te]
            
            # Simple Newton-Raphson
            beta = np.zeros(Xtr.shape[1])
            for _ in range(20):
                z = Xtr @ beta
                z = np.clip(z, -20, 20)
                p = expit(z)
                p = np.clip(p, 1e-8, 1 - 1e-8)
                
                W = p * (1 - p)
                W = np.maximum(W, 1e-7)
                
                sqrt_W = np.sqrt(W)
                XW = Xtr * sqrt_W[:, None]
                H = XW.T @ XW + 0.01 * np.eye(Xtr.shape[1])
                
                try:
                    L = np.linalg.cholesky(H)
                except:
                    break
                
                grad = Xtr.T @ (ytr - p)
                try:
                    delta = np.linalg.solve(L.T, np.linalg.solve(L, grad))
                except:
                    break
                
                beta += 0.5 * delta
                
                if np.max(np.abs(delta)) < 1e-4:
                    break
            
            # Test set log-likelihood
            z_te = Xte @ beta
            z_te = np.clip(z_te, -20, 20)
            p_te = expit(z_te)
            p_te = np.clip(p_te, 1e-10, 1 - 1e-10)
            
            loglik = np.sum(yte * np.log(p_te) + (1 - yte) * np.log(1 - p_te))
            return float(loglik)
            
        except Exception:
            return float("-inf")
    
    def better_than(cand_tuple, best_tuple, eps=EPS):
        """Lexicographic 비교"""
        for a, b in zip(cand_tuple, best_tuple):
            if a > b + eps:
                return True
            if b > a + eps:
                return False
        return False
    
    def _mask_from_loc(loc_idx, p_with_intercept):
        """Local indices → binary mask"""
        m = np.zeros(p_with_intercept, dtype=int)
        m[0] = 1  # intercept
        if loc_idx is not None:
            loc = np.asarray(loc_idx, dtype=int).ravel()
            if loc.size > 0:
                m[1 + loc] = 1
        return m
    
    def map_global_to_local(global_seed, partition_indices):
        """Global → Local 변환"""
        if not global_seed:
            return np.array([], dtype=int)
        pos = {int(g): i for i, g in enumerate(partition_indices)}
        loc = [pos[g] for g in map(int, global_seed) if int(g) in pos]
        return np.asarray(loc, dtype=int)
    
    def run_trial_with_method(method, parti, partition_DataX, partition_indices, init_loc=None):
        """
        단일 메서드 실행
        method: "SAM", "CBS", "SSVS"
        """
        global DataP, DataX, maxpredictor, maxvar, vn, bestx, cor, modsave, fsave
        global accept_loc, total_loc, bestvalue, total_iteration, stepscale, warm, savestep
        
        selected_global = []
        selected_loc = []
        pips = None
        S_post = S_pip = S_fdr = S_cv = float("-inf")
        method_name = method
        
        try:
            if method == "SAM":
                # SAM 설정
                sam_X = np.c_[np.ones(DataNum), partition_DataX]
                DataP = sam_X.shape[1]
                DataX = sam_X
                
                # 로지스틱용 줄인 iteration
                total_iteration = 200 * DataP
                stepscale = 50 * DataP
                warm = 50 * DataP
                savestep = max(1, DataP // 3)
                maxpredictor = min(50, DataP)
                maxvar = maxpredictor
                vn = 1.0 / pow(DataP, 0.6)
                
                print(f"     SAM: {total_iteration} iterations, DataP={DataP}")
                
                # 초기화
                if init_loc is not None:
                    init_loc_arr = np.asarray(init_loc, dtype=int).ravel()
                    if init_loc_arr.size > maxvar:
                        init_loc_arr = init_loc_arr[:maxvar]
                    bestx = _mask_from_loc(init_loc_arr, DataP)
                else:
                    bestx = np.zeros(DataP, dtype=int)
                    bestx[0] = 1  # intercept
                
                cor = np.zeros(DataP)
                modsave = np.zeros((maxvar + 1, DataP), dtype=int)
                fsave = np.full(maxvar + 1, 1e200)
                accept_loc = 0.0
                total_loc = 0.0
                bestvalue = 1e200
                
                initialize_all_globals()
                
                # SAMC 실행
                print(f"     Running SAMC (parti={parti})...")
                start_time = time.time()
                
                samcfunction.samc(parti, 1.0, 100)
                
                elapsed = time.time() - start_time
                print(f"     SAMC done in {elapsed:.1f}s")
                
                print(f"     Running FDR...")
                Fdr.FDR(parti)
                print(f"     FDR done")
                
                # 결과 추출
                pips = np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None
                q2 = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None
                
                # 결과 검증
                if pips is not None:
                    print(f"     PIPs: min={np.min(pips):.4f}, max={np.max(pips):.4f}, mean={np.mean(pips):.4f}")
                if q2 is not None:
                    print(f"     Q2:   min={np.min(q2):.4f}, max={np.max(q2):.4f}, mean={np.mean(q2):.4f}")
                
                # 선택 로직
                selected_loc = np.array([], dtype=int)
                
                # 1) bestx에서 선택
                if isinstance(bestx, np.ndarray) and bestx.shape[0] == DataP:
                    mask_no_intercept = (bestx[1:] != 0)
                    if np.any(mask_no_intercept):
                        selected_loc = np.where(mask_no_intercept)[0]
                        print(f"     From bestx: {len(selected_loc)} vars")
                
                # 2) Q2 threshold
                if selected_loc.size == 0 and q2 is not None and q2.size == partition_DataX.shape[1]:
                    q2v = np.asarray(q2, dtype=float)
                    good = np.isfinite(q2v)
                    idx_q = np.where(good & (q2v < Qpoint1_stage1))[0]
                    if idx_q.size > 0:
                        selected_loc = idx_q
                        print(f"     From Q2 < {Qpoint1_stage1}: {len(selected_loc)} vars")
                
                # 3) PIP threshold
                if selected_loc.size == 0 and pips is not None and pips.size == partition_DataX.shape[1]:
                    pv = np.asarray(pips, dtype=float)
                    good = np.isfinite(pv)
                    idx_p = np.where(good & (pv > 0.3))[0]
                    if idx_p.size > 0:
                        selected_loc = idx_p
                        print(f"     From PIP > 0.3: {len(selected_loc)} vars")
                
                # 4) Fallback: Top-k
                if selected_loc.size == 0:
                    k = max(1, min(10, maxvar, partition_DataX.shape[1]))
                    if q2 is not None and np.isfinite(q2).any():
                        selected_loc = np.argsort(q2)[:k]
                        print(f"     Fallback: Top-{k} by Q2")
                    elif pips is not None and np.isfinite(pips).any():
                        selected_loc = np.argsort(-pips)[:k]
                        print(f"     Fallback: Top-{k} by PIP")
                    else:
                        selected_loc = np.arange(k, dtype=int)
                        print(f"     Fallback: First {k} vars")
                
                selected_loc = np.asarray(selected_loc, dtype=int).ravel()
                selected_global = partition_indices[selected_loc]
                
                print(f"     SAM selected: {len(selected_global)} vars")
                
                # Strength 계산
                S_pip = pip_strength(pips, selected_loc)
                S_fdr = fdr_strength(q2, selected_loc)
                S_cv = logistic_cv_strength(partition_DataX, DataY, selected_loc)
                
                # Posterior 근사
                if selected_loc.size > 0:
                    mask = _mask_from_loc(selected_loc, DataP)
                    try:
                        S_post = -float(cost.cost(mask))
                    except:
                        S_post = float("-inf")
                else:
                    S_post = float("-inf")
            
            elif method in ("CBS", "SSVS"):
                # CBS/SSVS 설정
                p_part = partition_DataX.shape[1]
                pi = min(0.25, max(0.03, 55.0 / max(1, p_part)))
                phi_val = 0.88 if method == "CBS" else 0.0
                
                print(f"     {method}: n_iter={mcmc_iterations_stage1}, phi={phi_val:.2f}")
                
                modeler = HybridCBSLogitFinal(
                    X=partition_DataX,
                    y=DataY,
                    random_state=int(time.time() * 1000) % 100000,
                    screen_top=p_part,
                    phi=phi_val,
                    max_vars=min(180, p_part),
                    prior_pi=pi,
                    H=1200.0,
                    y_add_prob=0.92
                )
                
                # 초기 gamma
                init_gamma = None
                if init_loc is not None:
                    loc = np.asarray(init_loc, dtype=int).ravel()
                    if loc.size > 0 and loc.size <= modeler.m:
                        init_gamma = np.zeros(modeler.m, dtype=int)
                        init_gamma[loc] = 1
                
                if init_gamma is None:
                    init_k = min(28, modeler.m)
                else:
                    init_k = init_gamma.sum()
                
                print(f"     Starting MCMC with init_k={init_k}...")
                start_time = time.time()
                
                # MCMC 실행
                res = modeler.run(
                    n_iter=mcmc_iterations_stage1,
                    burn=mcmc_burn_in_stage1,
                    thin=25,
                    init_k=init_k
                )
                
                elapsed = time.time() - start_time
                print(f"     {method} done in {elapsed:.1f}s")
                
                samples = res["samples"]
                pips = modeler.inclusion_prob(samples)
                
                print(f"     PIPs: min={np.min(pips):.4f}, max={np.max(pips):.4f}, mean={np.mean(pips):.4f}")
                
                # Adaptive PIP threshold
                high_pip_count = np.sum(pips > 0.5)
                med_pip_count = np.sum(pips > 0.3)
                low_pip_count = np.sum(pips > 0.2)
                
                print(f"     PIP distribution: >0.5: {high_pip_count}, >0.3: {med_pip_count}, >0.2: {low_pip_count}")
                
                if high_pip_count >= 10:
                    # 전략 1: PIP > 0.5
                    selected_loc = np.where(pips > 0.5)[0]
                    strategy = "PIP > 0.5"
                elif med_pip_count >= 20:
                    # 전략 2: PIP > 0.3
                    selected_loc = np.where(pips > 0.3)[0]
                    strategy = "PIP > 0.3"
                elif low_pip_count >= 30:
                    # 전략 3: PIP > 0.2
                    selected_loc = np.where(pips > 0.2)[0]
                    strategy = "PIP > 0.2"
                else:
                    # 전략 4: Top-k
                    k = min(50, len(pips))
                    selected_loc = np.argsort(-pips)[:k]
                    strategy = f"Top-{k}"
                
                print(f"     Selection strategy: {strategy} → {len(selected_loc)} vars")
                
                # Global 변환
                selected_global = partition_indices[selected_loc]
                if len(selected_loc) > 0:
                    test_gamma = np.zeros(modeler.m, dtype=int)
                    test_gamma[selected_loc] = 1
                    S_post = float(modeler._log_post(test_gamma))
                    print(f"     S_post (PIP-based): {S_post:.3f}")
                else:
                    S_post = float("-inf")
                
                S_pip = pip_strength(pips, selected_loc)
                S_fdr = float("-inf")
                S_cv = logistic_cv_strength(partition_DataX, DataY, selected_loc)
        except Exception as e:
            print(f"[ERROR] run_trial_with_method({method_name}) failed: {e}")
            import traceback
            traceback.print_exc()
        
        return (
            list(selected_global),
            list(selected_loc),
            pips,
            (S_post, S_pip, S_fdr, S_cv),
            {"S_post": S_post, "S_pip": S_pip, "S_fdr": S_fdr, "S_cv": S_cv},
            method_name
        )
    
    def ssvs_warmstart(X_part):
        """SSVS로 초기 warm-start 변수 찾기"""
        p_part = X_part.shape[1]
        if p_part <= 0:
            return np.array([], dtype=int)
        
        pi = min(0.25, max(0.03, 55.0 / max(1, p_part)))
        
        modeler = HybridCBSLogitFinal(
            X=X_part,
            y=DataY,
            random_state=int(time.time()) % 1000,
            screen_top=p_part,
            phi=0.0,  # SSVS
            max_vars=min(100, p_part),
            prior_pi=pi,
            H=1200.0
        )
        
        res = modeler.run(n_iter=1000, burn=500, thin=10, init_k=15)
        samples = res["samples"]
        
        # MAP
        best_lp = -np.inf
        best_gamma = None
        for g in samples:
            lp = float(modeler._log_post(g))
            if lp > best_lp:
                best_lp = lp
                best_gamma = np.asarray(g, dtype=int)
        
        if best_gamma is not None and best_gamma.sum() > 0:
            return np.where(best_gamma != 0)[0]
        
        # Fallback: PIP
        pips = modeler.inclusion_prob(samples)
        if pips is None or not np.isfinite(pips).any():
            return np.array([], dtype=int)
        
        k = max(1, min(5, p_part))
        return np.argsort(-pips)[:k]
    
    # --- Master selection map ---
    master_selection_map = {}  # {global_var_idx: partition_id}
    partition_visit_counts = {i: 0 for i in range(1, partnumber + 1)}
    
    # --- Main Loop: Turns ---
    for outer in range(1, OUTER_REPEATS + 1):
        print(f"\n{'#'*80}")
        print(f"##### TURN {outer}/{OUTER_REPEATS} #####")
        print(f"{'#'*80}")
        
        # 방문 전략
        if outer == 1:
            visit = np.arange(1, partnumber + 1)
            print(f"[Strategy] Initializing: Visiting all {partnumber} partitions.")
            global_warmstart = []
        else:
            strategy_choice = np.random.choice(['one', 'two', 'all'], p=[0.5, 0.3, 0.2])
            if strategy_choice == 'one':
                visit = np.random.choice(np.arange(1, partnumber + 1), size=1, replace=False)
                print(f"[Strategy] Visiting 1 random partition: {visit}")
            elif strategy_choice == 'two' and partnumber >= 2:
                visit = np.random.choice(np.arange(1, partnumber + 1), size=2, replace=False)
                print(f"[Strategy] Visiting 2 random partitions: {visit}")
            else:
                visit = np.arange(1, partnumber + 1)
                print(f"[Strategy] Visiting all {partnumber} partitions.")
            
            global_warmstart = list(master_selection_map.keys())
        
        for p in visit:
            partition_visit_counts[int(p)] += 1
        
        current_turn_stage1_results = {}
        
        # === Stage 1: 각 파티션 처리 ===
        for parti in visit:
            current_parti = int(parti)
            print(f"\n{'='*80}")
            print(f"Processing Partition {current_parti}/{partnumber} (turn={outer})")
            print(f"{'='*80}")
            
            # 파티션 범위
            datapcad = LDataP // partnumber
            remainder = LDataP % partnumber
            start_idx = (current_parti - 1) * datapcad + min(current_parti - 1, remainder)
            end_idx = start_idx + datapcad - 1
            if current_parti <= remainder:
                end_idx += 1
            
            partition_indices = np.arange(start_idx, min(LDataP, end_idx + 1))
            partition_DataX = LDataX[:, partition_indices]
            
            print(f"Partition range: {partition_indices[0]} ~ {partition_indices[-1]} ({len(partition_indices)} vars)")
            
            # Warmstart 초기화
            if outer == 1:
                # Turn 1: Random
                num_vars = partition_DataX.shape[1]
                if num_vars > 0:
                    rand_k = np.random.randint(1, min(10, num_vars + 1))
                    init_seed = np.random.choice(num_vars, rand_k, replace=False)
                else:
                    init_seed = np.array([], dtype=int)
                init_source = "Random (Turn 1)"
            else:
                # Turn 2+: Warm-start
                overlap_loc = map_global_to_local(global_warmstart, partition_indices)
                if overlap_loc.size > 0:
                    init_seed = overlap_loc
                    init_source = "WarmStart(overlap)"
                else:
                    try:
                        init_seed = ssvs_warmstart(partition_DataX)
                        init_source = "SSVS warmstart" if init_seed.size > 0 else "SSVS (empty)"
                    except Exception as e:
                        print(f"SSVS warmstart failed: {e}")
                        init_seed = np.array([], dtype=int)
                        init_source = "SSVS (failed)"
            
            # 초기 상태
            best_selected_loc = init_seed.tolist()
            best_selected_global = partition_indices[init_seed].tolist()
            best_pips = None
            best_tuple = (
                float("-inf"),  # S_post
                float("-inf"),  # S_pip
                float("-inf"),  # S_fdr
                logistic_cv_strength(partition_DataX, DataY, init_seed)  # S_cv
            )
            best_comp = {
                "S_post": best_tuple[0],
                "S_pip": best_tuple[1],
                "S_fdr": best_tuple[2],
                "S_cv": best_tuple[3]
            }
            best_method = init_source
            
            warmstart_loc = np.asarray(init_seed, dtype=int)
            print(f"   -> a1 init ({init_source}): selected={len(best_selected_global)}, S_cv={best_comp['S_cv']:.6f}")
            
            # 메서드 랜덤 선택 (1번만 실행)
            RANDOM_METHODS = ["SAM", "CBS", "SSVS"]
            RANDOM_WEIGHTS = [1, 1, 1]  # 1:1:1 비율
            
            # 랜덤하게 하나 선택
            selected_method = random.choices(RANDOM_METHODS, weights=RANDOM_WEIGHTS, k=1)[0]
            
            print(f"\n   -> a2 method selected: {selected_method}")
            
            # 선택된 메서드 1번 실행
            cand = run_trial_with_method(
                selected_method,
                current_parti,
                partition_DataX,
                partition_indices,
                init_loc=warmstart_loc
            )
            
            (cand_selected_global, cand_selected_loc, cand_pips,
             cand_tuple, cand_comp, m_name) = cand
            
            improved = better_than(cand_tuple, best_tuple, eps=EPS)
            verdict = ">> 갱신" if improved else "유지"
            
            print(f"     Result ({m_name}): "
                  f"S_post={cand_comp['S_post']:.6f}, "
                  f"S_pip={cand_comp['S_pip']:.6f}, "
                  f"S_fdr={cand_comp['S_fdr']:.6f}, "
                  f"S_cv={cand_comp['S_cv']:.6f}  {verdict}")
            
            if improved:
                best_selected_global = cand_selected_global
                best_selected_loc = cand_selected_loc
                best_pips = cand_pips
                best_tuple = cand_tuple
                best_comp = cand_comp
                best_method = m_name
            
            # 최종 결과
            best_selected_global_sorted = sorted(map(int, best_selected_global))
            current_turn_stage1_results[current_parti] = best_selected_global_sorted
            
            print(f"\n   -> Partition {current_parti} Final: {len(best_selected_global_sorted)} vars selected ({best_method})")
            
            # True 변수 확인
            if len(true_idx) > 0:
                hits = len(set(best_selected_global_sorted) & set(true_idx))
                true_in_part = len(set(partition_indices) & set(true_idx))
                print(f"      True hits: {hits}/{true_in_part}")
        
        # --- Master list 업데이트 ---
        print(f"\n{'='*80}")
        print("Updating Master Selection List")
        print(f"{'='*80}")
        
        for parti in visit:
            parti_id = int(parti)
            
            # 기존 변수 제거
            keys_to_remove = [k for k, v in master_selection_map.items() if v == parti_id]
            if keys_to_remove:
                print(f"   - Removing {len(keys_to_remove)} old variables from partition {parti_id}")
                for k in keys_to_remove:
                    del master_selection_map[k]
            
            # 새 변수 추가
            new_vars = current_turn_stage1_results.get(parti_id, [])
            if new_vars:
                print(f"   - Adding {len(new_vars)} new variables from partition {parti_id}")
                for var_idx in new_vars:
                    master_selection_map[var_idx] = parti_id
        
        print(f"\nCurrent Master List: {len(master_selection_map)} unique variables")
        
        stage2_input_vars_raw = sorted(list(master_selection_map.keys()))

        MAX_STAGE2_INPUT = 200  # 최대 200개로 제한

        if len(stage2_input_vars_raw) > MAX_STAGE2_INPUT:
            print(f"\n⚠️  Master list too large ({len(stage2_input_vars_raw)}). Pre-screening to {MAX_STAGE2_INPUT}...")
            
            # 방법 1: CBS로 빠른 pre-screening
            try:
                print("Running CBS pre-screening...")
                pre_X = LDataX[:, stage2_input_vars_raw]
                
                pre_cbs = HybridCBSLogitFinal(
                    X=pre_X,
                    y=DataY,
                    random_state=123,
                    screen_top=len(stage2_input_vars_raw),
                    phi=0.9,
                    max_vars=MAX_STAGE2_INPUT,
                    prior_pi=0.15,
                    H=1200.0
                )
                
                pre_res = pre_cbs.run(n_iter=3000, burn=1000, thin=20, init_k=50)
                pre_pips = pre_cbs.inclusion_prob(pre_res["samples"])
                
                # Top MAX_STAGE2_INPUT 선택
                top_indices = np.argsort(-pre_pips)[:MAX_STAGE2_INPUT]
                stage2_input_vars = [stage2_input_vars_raw[i] for i in top_indices]
                
                print(f"✓ Pre-screened to {len(stage2_input_vars)} variables using CBS")
                
                # True 변수 확인
                if len(true_idx) > 0:
                    true_kept = len(set(stage2_input_vars) & set(true_idx))
                    true_lost = len(set(stage2_input_vars_raw) & set(true_idx)) - true_kept
                    print(f"  True variables kept: {true_kept}")
                    if true_lost > 0:
                        print(f"  ⚠️  True variables lost: {true_lost}")
                
            except Exception as e:
                print(f"CBS pre-screening failed: {e}")
                # Fallback: 랜덤 샘플링
                stage2_input_vars = list(np.random.choice(
                    stage2_input_vars_raw,
                    size=MAX_STAGE2_INPUT,
                    replace=False
                ))
                print(f"✓ Randomly sampled to {len(stage2_input_vars)} variables")
        else:
            stage2_input_vars = stage2_input_vars_raw

        print(f"Final Stage 2 input: {len(stage2_input_vars)} variables")
                
        # === Stage 2: Final refinement ===
        stage2_input_vars = sorted(list(master_selection_map.keys()))
        
        if not stage2_input_vars:
            print("\n⚠️  No variables in master list. Skipping Stage 2.")
            continue
        
        print(f"\n{'='*80}")
        print(f"Stage 2: Final Refinement on {len(stage2_input_vars)} variables")
        print(f"{'='*80}")
        
        # Stage 2 데이터 구성
        DataX_final = LDataX[:, stage2_input_vars]
        final_X = np.c_[np.ones(DataNum), DataX_final]
        
        DataP = final_X.shape[1]
        DataX = final_X
        
        # Stage 2 파라미터 (요구사항대로)
        total_iteration = 800 * DataP
        stepscale = 200 * DataP
        warm = 200 * DataP
        savestep = max(1, DataP // 3)
        maxpredictor = min(45, DataP)
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.6)
        
        print(f"Stage 2 parameters:")
        print(f"  total_iteration = {total_iteration} (400 * {DataP})")
        print(f"  warm = {warm} (50 * {DataP})")
        print(f"  maxvar = {maxvar}")
        
        # 초기화
        bestx = np.zeros(DataP, dtype=int)
        bestx[0] = 1  # intercept
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = 0.0
        total_loc = 0.0
        bestvalue = 1e200
        
        initialize_all_globals()
        
        # SAM만 실행
        FINAL_PART_ID = 900 + outer
        try:
            print("\nRunning final SAM...")
            start_time = time.time()
            
            samcfunction.samc(FINAL_PART_ID, 1.0, 100)
            
            elapsed = time.time() - start_time
            print(f"Final SAM completed in {elapsed:.1f}s")
            
            print("Computing final FDR...")
            Fdr.FDR(FINAL_PART_ID)
            print("Final FDR completed")
            
        except Exception as e:
            print(f"Final SAM/FDR failed: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        # Q2 추출
        Q2_final = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None
        
        if Q2_final is None:
            print("⚠️ Final Q2 calculation failed.")
            continue
        
        print(f"\nFinal Q2 statistics:")
        print(f"  Min:  {np.min(Q2_final):.6f}")
        print(f"  Max:  {np.max(Q2_final):.6f}")
        print(f"  Mean: {np.mean(Q2_final):.6f}")
        print(f"  Median: {np.median(Q2_final):.6f}")
        
        # Q2 < Qpoint2
        final_mask = Q2_final < Qpoint2_stage2
        below_count = np.sum(final_mask)
        
        print(f"\nVariables with Q2 < {Qpoint2_stage2}: {below_count}")
        
        if below_count == 0 or np.min(Q2_final) > 0.6:
            print(f"\n⚠️  Q2-based selection failed (min Q2={np.min(Q2_final):.3f})")
            print("Falling back to CBS for final selection...")
            
            try:
                fallback_cbs = HybridCBSLogitFinal(
                    X=DataX_final,
                    y=DataY,
                    random_state=int(time.time() * 1000) % 100000,
                    screen_top=DataX_final.shape[1],
                    phi=0.90,
                    max_vars=min(100, DataX_final.shape[1]),
                    prior_pi=0.20,
                    H=1200.0,
                    y_add_prob=0.92
                )
                
                print(f"Running CBS on {DataX_final.shape[1]} variables...")
                start_cbs = time.time()
                
                fallback_res = fallback_cbs.run(
                    n_iter=10000,
                    burn=3000,
                    thin=35,
                    init_k=min(40, DataX_final.shape[1] // 2)
                )
                
                elapsed_cbs = time.time() - start_cbs
                print(f"CBS completed in {elapsed_cbs:.1f}s")
                
                fallback_pips = fallback_cbs.inclusion_prob(fallback_res["samples"])
                
                print(f"CBS PIPs: min={np.min(fallback_pips):.4f}, max={np.max(fallback_pips):.4f}, mean={np.mean(fallback_pips):.4f}")
                
                # 선택 전략
                high_pip_count = np.sum(fallback_pips > 0.5)
                med_pip_count = np.sum(fallback_pips > 0.3)
                
                if high_pip_count >= 10:
                    # PIP > 0.5
                    final_mask_cbs = fallback_pips > 0.5
                    print(f"Using PIP > 0.5: {high_pip_count} variables")
                elif med_pip_count >= 20:
                    # PIP > 0.3
                    final_mask_cbs = fallback_pips > 0.3
                    print(f"Using PIP > 0.3: {med_pip_count} variables")
                else:
                    # Top-50
                    k_top = min(50, DataX_final.shape[1])
                    top_k_cbs = np.argsort(-fallback_pips)[:k_top]
                    final_mask_cbs = np.zeros(len(fallback_pips), dtype=bool)
                    final_mask_cbs[top_k_cbs] = True
                    print(f"Using Top-{k_top} by PIP")
                
                final_indices = [stage2_input_vars[i] for i in np.where(final_mask_cbs)[0]]
                
                print(f"✓ CBS fallback: selected {len(final_indices)} variables")
                
            except Exception as e_cbs:
                print(f"❌ CBS fallback failed: {e_cbs}")
                import traceback
                traceback.print_exc()
                
                # 최후의 수단: Top-k by Q2
                print("\nUsing Top-k by Q2 as final fallback...")
                k = min(50, len(Q2_final))
                top_k_idx = np.argsort(Q2_final)[:k]
                final_mask = np.zeros(len(Q2_final), dtype=bool)
                final_mask[top_k_idx] = True
                final_indices = [stage2_input_vars[i] for i in np.where(final_mask)[0]]

        else:    
            # Adaptive threshold
            MIN_FINAL_VARS = 10
            if below_count < MIN_FINAL_VARS:
                k = min(MIN_FINAL_VARS, len(Q2_final))
                top_k_idx = np.argsort(Q2_final)[:k]
                adaptive_thresh = Q2_final[top_k_idx[-1]]
                print(f"⚠️  Too few selected. Using Top-{k} strategy (threshold={adaptive_thresh:.3f})")
                final_mask = np.zeros(len(Q2_final), dtype=bool)
                final_mask[top_k_idx] = True
            
            final_indices = [stage2_input_vars[i] for i in np.where(final_mask)[0]]

        
        # 결과 출력
        print(f"\n{'='*80}")
        print(f"Stage 2 Complete (turn={outer}): {len(final_indices)} variables selected")
        print(f"{'='*80}")
        
        if final_indices:
            print(f"Selected: {sorted(final_indices)}")
            
            # True 변수 확인
            if len(true_idx) > 0:
                hits = len(set(final_indices) & set(true_idx))
                print(f"\n✅ True hits: {hits}/{len(true_idx)}")
                print(f"   Recall: {hits/len(true_idx)*100:.1f}%")
                print(f"   Precision: {hits/len(final_indices)*100:.1f}%")
                
                if hits > 0:
                    true_selected = sorted(set(final_indices) & set(true_idx))
                    print(f"   Selected true vars: {true_selected}")
                
                missed = sorted(set(true_idx) - set(final_indices))
                if missed:
                    print(f"   Missed true vars: {missed[:10]}..." if len(missed) > 10 else f"   Missed true vars: {missed}")
        else:
            print("⚠️  No variables selected in final stage")
        
        # 결과 저장
        out_path = get_result_path(f"turn_{outer:03d}_final_selection.tsv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("global_index\tQ2\tselected\n")
            for i, gidx in enumerate(stage2_input_vars):
                is_selected = "YES" if gidx in final_indices else "NO"
                q2_val = Q2_final[i] if i < len(Q2_final) else np.nan
                f.write(f"{gidx}\t{q2_val:.6f}\t{is_selected}\n")
    
    # === Final Summary ===
    print(f"\n{'='*80}")
    print("FINAL SUMMARY")
    print(f"{'='*80}")
    
    print("\nPartition visit counts:")
    for p_id, count in sorted(partition_visit_counts.items()):
        print(f"  Partition {p_id}: {count} visits")
    
    print(f"\nFinal master list: {len(master_selection_map)} variables")
    
    if len(true_idx) > 0:
        master_hits = len(set(master_selection_map.keys()) & set(true_idx))
        print(f"\nTrue variables in master list: {master_hits}/{len(true_idx)}")
        print(f"Recall: {master_hits/len(true_idx)*100:.1f}%")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main_hybrid_logit()