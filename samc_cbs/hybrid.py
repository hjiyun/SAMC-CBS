import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import random
import math
import os
import sys
from contextlib import contextmanager

# 중간 산출물(ee_part*, FDR_part*, turn_* 등)을 쓰는 폴더. run_hybrid()가 정한다.
RESULT_DIR = None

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
lambda_param = 0.05
a = b = 1
vn = 0

# SAMC 에너지 범위 (원본 C main.c 값: 파티션 단계 100, 최종 단계 400; 구간 폭 1/scale = 1)
ENERGY_RANGE_STAGE1 = 100
ENERGY_RANGE_STAGE2 = 400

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

def _read_table(path, skip_header=0):
    """공백 구분 텍스트(.txt 등) 또는 쉼표 구분(.csv) 숫자 파일을 읽는다."""
    delim = "," if str(path).lower().endswith(".csv") else None
    return np.loadtxt(path, delimiter=delim, skiprows=skip_header, ndmin=2)


def load_data(x_path, y_path, standardize=True, skip_header=0):
    """X (표본 n행 x 변수 p열), y (n개)를 읽어 전역에 올린다.

    - y 는 평균을 뺀다.
    - X 는 열별로 평균을 빼고, standardize=True 이면 표준편차로 나눈다.
      (논문은 모든 설명변수가 표준화되어 있다고 가정한다.)
    """
    global LDataP, DataNum, LDataX, DataY
    y = _read_table(y_path, skip_header).ravel()
    X = _read_table(x_path, skip_header)
    if X.shape[0] != y.size and X.shape[1] == y.size:
        X = X.T
    if X.shape[0] != y.size:
        raise ValueError(f"X의 행 수({X.shape[0]})와 y의 길이({y.size})가 다릅니다.")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("X 또는 y 에 결측값/무한대가 있습니다. 먼저 처리해 주세요.")

    DataY = y - np.mean(y)
    X = X - np.mean(X, axis=0)
    if standardize:
        sd = X.std(axis=0)
        n_const = int(np.sum(sd < 1e-12))
        if n_const:
            print(f"[주의] 값이 일정한 열 {n_const}개는 0으로 남깁니다 (선택될 수 없음).")
        sd[sd < 1e-12] = 1.0
        X = X / sd
    LDataX = X
    DataNum, LDataP = LDataX.shape
    print(f"Data loaded: {DataNum} samples x {LDataP} features (standardize={standardize})")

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
# ======================================================================
# 메인: 턴 기반 점진적 갱신 로직 (오류 수정 최종본)
# ======================================================================
def run_hybrid(x_path, y_path, out_dir, turns=10, partitions=None, seed=None,
               stage2_rule="map", standardize=True, skip_header=0, freq_threshold=0.5):
    """SAMC + CBS 하이브리드 변수선택을 실행한다.

    x_path, y_path : 입력 파일 (X: n행 x p열, y: n개)
    out_dir        : 결과 폴더. 요약은 여기에, 중간 산출물은 out_dir/intermediate 에 쓴다.
    turns          : 턴(바깥 반복) 수
    partitions     : 파티션 수. None 이면 파티션당 변수 약 100개가 되도록 정한다.
    seed           : 난수 시드. 같은 시드·같은 입력·같은 설정이면 같은 결과가 나온다.
    stage2_rule    : 2단계 최종 선택 규칙. "map" | "mip" | "fdr"
    freq_threshold : 턴 간 선택 빈도가 이 값 이상인 변수를 최종 선택으로 적는다.

    반환: dict (selected, frequency, n_turns_scored, ...)
    """
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, maxpredictor
    global total_iteration, stepscale, warm, savestep, maxvar, vn
    global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue
    global RESULT_DIR

    if stage2_rule not in ("map", "mip", "fdr"):
        raise ValueError("stage2_rule 은 'map', 'mip', 'fdr' 중 하나여야 합니다.")

    os.makedirs(out_dir, exist_ok=True)
    RESULT_DIR = os.path.join(out_dir, "intermediate")
    os.makedirs(RESULT_DIR, exist_ok=True)

    if seed is not None:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))

    load_data(x_path, y_path, standardize=standardize, skip_header=skip_header)

    with open(get_result_path("Select_hybrid.log"), "w") as f:
        f.write("")

    if partitions is None:
        partitions = max(1, math.ceil(LDataP / 100.0))
    partitions = int(min(partitions, LDataP))

    # --- 파라미터 ---
    partnumber = partitions
    Qpoint1 = 0.5   
    Qpoint2 = 0.5   
    mcmc_iterations_stage1 = 2000
    mcmc_burn_in_stage1 = 1000
    OUTER_REPEATS = int(turns)
    PARTITION_WITH_REPLACEMENT = True     
    EPS = 1e-9 

    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    print(f"Running with {partnumber} partitions, approx. {datapcad} vars per partition")

    def pip_strength(pips, selected_idx):
        if pips is None: return float("-inf")
        if selected_idx is None: return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0: return float("-inf")
        p = pips[idx]
        return float(np.sum(safe_logit(p)))

    def fdr_strength(q2, selected_idx):
        if q2 is None: return float("-inf")
        if selected_idx is None: return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0: return float("-inf")
        return float(np.sum(1.0 - q2[idx]))

    def cv_strength_holdout(X_part, y, selected_idx):
        try:
            idx = np.asarray(selected_idx, dtype=int)
            if idx.size == 0: return float("-inf")
            X_sel = X_part[:, idx]
            n = X_sel.shape[0]
            if n < 6: return float("-inf")
            test_n = n // 3
            train_n = n - test_n
            perm = np.random.permutation(n)
            tr, te = perm[:train_n], perm[train_n:]
            Xtr = np.c_[np.ones(train_n), X_sel[tr]]
            ytr = y[tr]
            Xte = np.c_[np.ones(test_n),  X_sel[te]]
            yte = y[te]
            beta = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
            yhat = Xte @ beta
            mse = float(np.mean((yhat - yte) ** 2))
            return -mse
        except Exception:
            return float("-inf")

    def _mask_from_loc(loc_idx, p_with_intercept):
        m = np.zeros(p_with_intercept, dtype=int)
        m[0] = 1
        if loc_idx is not None:
            loc = np.asarray(loc_idx, dtype=int).ravel()
            if loc.size > 0: m[1 + loc] = 1
        return m

    def better_than(cand_tuple, best_tuple, eps=None):
        if eps is None: eps = EPS
        for a, b in zip(cand_tuple, best_tuple):
            if a > b + eps: return True
            if b > a + eps: return False
        return False

    def run_trial_with_method(method, parti, partition_DataX, partition_indices, sam_lite=False, init_loc=None):
        global DataP, DataX, maxpredictor, maxvar, vn, bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue, total_iteration, stepscale, warm, savestep
        selected_global, selected_loc, pips, S_post, S_pip, S_fdr, S_cv, method_name = [], [], None, float("-inf"), float("-inf"), float("-inf"), float("-inf"), method
        try:
            if method == "SAM":
                sam_X = np.c_[np.ones(DataNum), partition_DataX]
                DataP, DataX, total_iteration, stepscale, warm, savestep, maxpredictor, maxvar = sam_X.shape[1], sam_X, 400 * sam_X.shape[1], 30, 50 * sam_X.shape[1], max(1, sam_X.shape[1] // 2), min(45, sam_X.shape[1]), min(45, sam_X.shape[1])
                vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0
                if sam_lite:
                    total_iteration, warm, stepscale, maxpredictor, maxvar = min(total_iteration, 40 * DataP), min(warm, 15 * DataP), 15, min(20, DataP), min(20, DataP)
                if init_loc is not None:
                    init_loc = np.asarray(init_loc, dtype=int).ravel()
                    if init_loc.size > maxvar: init_loc = init_loc[:maxvar]
                bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue = _mask_from_loc(init_loc, DataP), np.zeros(DataP), np.zeros((maxvar + 1, DataP), dtype=int), np.full(maxvar + 1, 1e200), 0.0, 0.0, 1e200
                
                # 비용함수는 cost 모듈의 구현을 그대로 쓴다. (예전에는 여기서 Gram 행렬을
                # 미리 계산한 _fast_cost 로 바꿔 끼웠는데, samc()가 열을 정렬한 뒤에는
                # 그 행렬과 순서가 어긋나 포함확률이 다른 변수에 붙었다.)
                initialize_all_globals()
                with suppress_stdout():
                    samcfunction.samc(parti, 1.0, ENERGY_RANGE_STAGE1)
                    Fdr.FDR(parti)
                pips, q2, selected_loc = (np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None), (np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None), np.array([], dtype=int)
                # 최적 모형은 원래 변수 순서로 되돌린 besty 를 쓴다 (bestx 는 정렬된 순서)
                best_orig = getattr(samcfunction, "besty", None)
                if isinstance(best_orig, np.ndarray) and best_orig.shape[0] == DataP:
                    mask_no_intercept = (best_orig[1:] != 0)
                    if np.any(mask_no_intercept): selected_loc = np.where(mask_no_intercept)[0]
                if selected_loc.size == 0 and q2 is not None and q2.size == partition_DataX.shape[1]:
                    q2v=np.asarray(q2,dtype=float);good=np.isfinite(q2v);idx_q=np.where(good&(q2v<Qpoint1))[0];
                    if idx_q.size>0:selected_loc=idx_q
                if selected_loc.size == 0 and pips is not None and pips.size == partition_DataX.shape[1]:
                    pv=np.asarray(pips,dtype=float);good=np.isfinite(pv);idx_p=np.where(good&(pv>Qpoint1))[0];
                    if idx_p.size>0:selected_loc=idx_p
                if selected_loc is None or len(selected_loc)==0:
                    k=max(1,min(3,maxvar,partition_DataX.shape[1]));
                    if q2 is not None and np.isfinite(q2).any():selected_loc=np.argsort(q2)[:k]
                    elif pips is not None and np.isfinite(pips).any():selected_loc=np.argsort(-pips)[:k]
                    elif init_loc is not None and len(init_loc)>0:selected_loc=np.asarray(init_loc,dtype=int)[:k]
                    else:selected_loc=np.arange(k,dtype=int)
                selected_loc, selected_global = np.asarray(selected_loc,dtype=int).ravel(), partition_indices[selected_loc]
                S_post, S_pip, S_fdr, S_cv = (-float(cost.cost(_mask_from_loc(selected_loc, DataP))) if selected_loc.size > 0 else float("-inf")), pip_strength(pips, selected_loc), fdr_strength(q2, selected_loc), cv_strength_holdout(partition_DataX, DataY, selected_loc)
            elif method in ("CBS", "SSVS"):
                p_part=partition_DataX.shape[1];pi=min(0.1,max(1e-3,maxvar/max(1,p_part)));phi_val=1.0 if method=="CBS" else 0.0
                modeler=HybridCBS(X=partition_DataX,y=DataY,phi=phi_val,prior_inclusion_prob=pi,use_bernoulli_prior=True,shrinkage_lambda=0.2)
                init_gamma=None
                if init_loc is not None:
                    loc=np.asarray(init_loc,dtype=int).ravel();
                    if loc.size>0:init_gamma=np.zeros(modeler.p,dtype=int);init_gamma[loc]=1
                res=modeler.run_mcmc(mcmc_iterations_stage1,mcmc_burn_in_stage1,init_gamma=init_gamma);samples=res['samples'];pips=modeler.get_inclusion_probabilities(samples)
                best_lp, best_gamma = -np.inf, None
                for g in samples:
                    lp=float(modeler.log_posterior_probability(g));
                    if lp>best_lp:best_lp=lp;best_gamma=np.asarray(g,dtype=int)
                if best_gamma is not None and best_gamma.sum()>0:selected_loc,S_post=np.where(best_gamma!=0)[0],float(best_lp)
                else:selected_loc,S_post=np.array([],dtype=int),float("-inf")
                selected_global,S_pip,S_fdr,S_cv=partition_indices[selected_loc],(pip_strength(pips,selected_loc) if pips is not None else float("-inf")),float("-inf"),cv_strength_holdout(partition_DataX,DataY,selected_loc)
            else: method_name = str(method)
        except Exception as e: print(f"[WARN] run_trial_with_method({method_name}) failed: {e}")
        return list(selected_global), list(selected_loc), pips, (S_post,S_pip,S_fdr,S_cv), {"S_post":S_post,"S_pip":S_pip,"S_fdr":S_fdr,"S_cv":S_cv}, method_name

    def run_trial_with_random_init(partition_DataX, partition_indices):
        num_vars, rand_k = partition_DataX.shape[1], np.random.randint(1, partition_DataX.shape[1] + 1)
        selected_loc = np.random.choice(num_vars, rand_k, replace=False)
        selected_global = partition_indices[selected_loc]
        S_cv = cv_strength_holdout(partition_DataX, DataY, selected_loc)
        return selected_global.tolist(),selected_loc.tolist(),None,(float("-inf"),float("-inf"),float("-inf"),S_cv),{"S_post":float("-inf"),"S_pip":float("-inf"),"S_fdr":float("-inf"),"S_cv":S_cv},"RandomInit"

    N_RANDOM_TRIES, PIP_EPS, RANDOM_METHODS, RANDOM_WEIGHTS = 1, 1e-6, ["SAM","CBS","SSVS"], [1,1,1]

    def safe_logit(p):
        p = np.clip(p, PIP_EPS, 1.0 - PIP_EPS)
        return np.log(p / (1.0 - p))
    
    def map_global_to_local(global_seed, partition_indices):
        if not global_seed: return np.array([], dtype=int)
        pos = {int(g): i for i, g in enumerate(partition_indices)}
        loc = [pos[g] for g in map(int, global_seed) if int(g) in pos]
        return np.asarray(loc, dtype=int)
    
    def ssvs_warmstart(X_part):
        p_part = X_part.shape[1]
        if p_part <= 0: return np.array([], dtype=int)
        pi = min(0.1, max(1e-3, maxvar / max(1, p_part)))
        modeler = HybridCBS(X=X_part, y=DataY, phi=0.0, prior_inclusion_prob=pi, use_bernoulli_prior=True, shrinkage_lambda=0.2)
        res = modeler.run_mcmc(400, 200, init_gamma=None)
        samples = res["samples"]
        best_lp, best_gamma = -np.inf, None
        for g in samples:
            lp = float(modeler.log_posterior_probability(g))
            if lp > best_lp: best_lp, best_gamma = lp, np.asarray(g, dtype=int)
        if best_gamma is not None and best_gamma.sum() > 0: return np.where(best_gamma != 0)[0]
        pips = modeler.get_inclusion_probabilities(samples)
        if pips is None or not np.isfinite(pips).any(): return np.array([], dtype=int)
        k = max(1, min(3, maxvar, p_part))
        return np.argsort(-pips)[:k]

    master_selection_map = {} 
    selection_counts = np.zeros(LDataP, dtype=int)   # 턴별 최종 선택 횟수
    n_turns_scored = 0
    partition_visit_counts = {i: 0 for i in range(1, partnumber + 1)}

    for outer in range(1, OUTER_REPEATS + 1):
        print(f"\n##### TURN {outer}/{OUTER_REPEATS} #####")

        if outer == 1:
            visit = np.arange(1, partnumber + 1)
            print(f"[Strategy] Initializing: Visiting all {partnumber} partitions.")
            global_warmstart = []
        else:
            strategy_choice = np.random.choice(['one', 'two', 'all'])
            if strategy_choice == 'one':
                visit = np.random.choice(np.arange(1, partnumber + 1), size=1, replace=False)
                print(f"[Strategy] Visiting 1 random partition: {visit}")
            elif strategy_choice == 'two' and partnumber >= 2:
                visit = np.random.choice(np.arange(1, partnumber + 1), size=2, replace=False)
                print(f"[Strategy] Visiting 2 random partitions: {visit}")
            else:
                visit = np.arange(1, partnumber + 1)
                print(f"[Strategy] Visiting all {partnumber} partitions in order.")
            global_warmstart = list(master_selection_map.keys())

        for p in visit:
            partition_visit_counts[int(p)] += 1

        current_turn_stage1_results = {}

        for parti in visit:
            current_parti = int(parti)
            print(f"\n=== Processing Partition {current_parti}/{partnumber} (turn={outer}) ===")
            partition_indices = np.arange((current_parti - 1) * datapcad, min(current_parti * datapcad, LDataP))
            partition_DataX = LDataX[:, partition_indices]
            
            if outer == 1:
                num_vars = partition_DataX.shape[1]
                if num_vars > 0:
                    rand_k = np.random.randint(1, num_vars + 1)
                    init_seed = np.random.choice(num_vars, rand_k, replace=False)
                else:
                    init_seed = np.array([], dtype=int)
                init_source = "Random (Turn 1)"
            else:
                overlap_loc = map_global_to_local(global_warmstart, partition_indices)
                if overlap_loc.size > 0:
                    init_seed = overlap_loc
                    init_source = "WarmStart(overlap)"
                else:
                    try:
                        init_seed = ssvs_warmstart(partition_DataX)
                        init_source = "SSVS warmstart" if init_seed.size > 0 else "SSVS (no selection)"
                    except Exception:
                        init_seed = np.array([], dtype=int)
                        init_source = "SSVS (failed)"

            best_selected_loc = init_seed.tolist()
            best_selected_global = partition_indices[init_seed].tolist()
            best_pips = None
            best_tuple = (float("-inf"), float("-inf"), float("-inf"), cv_strength_holdout(partition_DataX, DataY, init_seed))
            best_comp = {"S_post": best_tuple[0], "S_pip": best_tuple[1], "S_fdr": best_tuple[2], "S_cv": best_tuple[3]}
            best_method = init_source

            warmstart_loc = np.asarray(init_seed, dtype=int)
            print(f"   -> a1 init ({init_source}): selected={len(best_selected_global)}, S_cv={best_comp.get('S_cv'):.6f}")

            for t in range(1, N_RANDOM_TRIES + 1):
                method2 = random.choices(RANDOM_METHODS, weights=RANDOM_WEIGHTS, k=1)[0]
                cand = run_trial_with_method(method2, current_parti, partition_DataX, partition_indices, sam_lite=(method2 == "SAM"), init_loc=warmstart_loc)
                (cand_selected_global, cand_selected_loc, cand_pips, cand_tuple, cand_comp, m2) = cand
                improved = better_than(cand_tuple, best_tuple, eps=EPS)
                verdict = ">> 갱신" if improved else "유지"
                print(f"     - a2 try {t:02d} ({m2}): S_post={cand_comp.get('S_post'):.6f}, S_pip={cand_comp.get('S_pip'):.6f}, S_fdr={cand_comp.get('S_fdr'):.6f}, S_cv={cand_comp.get('S_cv'):.6f}  {verdict}")
                if improved:
                    best_selected_global = cand_selected_global; best_selected_loc = cand_selected_loc
                    best_pips = cand_pips; best_tuple = cand_tuple; best_comp = cand_comp
                    best_method = m2; warmstart_loc = np.asarray(cand_selected_loc, dtype=int)

            best_selected_global_sorted = sorted(map(int, best_selected_global))
            current_turn_stage1_results[current_parti] = best_selected_global_sorted
            print(f"   -> Partition {current_parti} Result: {len(best_selected_global_sorted)} vars selected ({best_method})")

        print("\n--- Updating Master Selection List based on Stage 1 results ---")
        for parti in visit:
            parti_id = int(parti)
            keys_to_remove = [k for k, v in master_selection_map.items() if v == parti_id]
            if keys_to_remove:
                print(f"   - Removing {len(keys_to_remove)} old variables from partition {parti_id}.")
                for k in keys_to_remove: del master_selection_map[k]
            
            new_vars_for_parti = current_turn_stage1_results.get(parti_id, [])
            if new_vars_for_parti:
                print(f"   - Adding {len(new_vars_for_parti)} new variables from partition {parti_id}.")
                for var_idx in new_vars_for_parti: master_selection_map[var_idx] = parti_id
        
        print("\n--- Current State of Master Selection List (Candidates for Stage 2) ---")
        vars_by_partition = {i: [] for i in range(1, partnumber + 1)}
        for var_idx, part_id in master_selection_map.items():
            vars_by_partition[part_id].append(var_idx)
        
        for part_id, var_list in vars_by_partition.items():
            if var_list:
                print(f"  Partition {part_id}: {len(var_list)} vars -> {sorted(var_list)}")


        stage2_input_vars = sorted(list(master_selection_map.keys()))
        print(f"\n--- Stage 1 Complete (turn={outer}): {len(stage2_input_vars)} unique variables in master list ---")

        if not stage2_input_vars:
            print("Stage 2: No variables in master list. Skipping to next turn.")
            continue

        DataX_final = LDataX[:, stage2_input_vars]
        final_X = np.c_[np.ones(DataNum), DataX_final]
        DataP, DataX = final_X.shape[1], final_X
        total_iteration, warm, stepscale, savestep, maxpredictor, maxvar = 400 * DataP, 50 * DataP, 30, max(1, DataP // 2), min(45, DataP), min(45, DataP)
        vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0
        bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue = np.zeros(DataP,dtype=int), np.zeros(DataP), np.zeros((maxvar+1,DataP),dtype=int), np.full(maxvar+1,1e200), 0.0, 0.0, 1.2e200
        
        initialize_all_globals()
        FINAL_PART_ID = 900 + outer
        with suppress_stdout():
            samcfunction.samc(FINAL_PART_ID, 1.0, ENERGY_RANGE_STAGE2)
            Fdr.FDR(FINAL_PART_ID)

        Q2_final = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None
        if Q2_final is None:
            print("Stage 2: Q2 calculation failed. Skipping final selection for this turn.")
            continue
        
        # ---- 2단계 최종 선택 규칙 ----
        # 후보가 10여 개뿐이고 대부분이 참 신호라, 귀무가 다수임을 전제로 하는
        # FDR 혼합모형(Q2)은 참 변수를 대부분 버린다. 그래서 FDR 대신 아래 규칙을 쓴다.
        MIP_final = np.asarray(Fdr.datap, dtype=float)[1:]          # 주변 포함확률 (원래 순서)
        best_final = np.asarray(samcfunction.besty, dtype=int)[1:]  # MAP 모형 (원래 순서)

        if stage2_rule == "map":
            # MAP 모형: SAMC가 찾은 사후확률 최대 모형 (논문 3.1절 (c))
            final_mask = best_final != 0
        elif stage2_rule == "mip":
            # 주변 포함확률이 0.5를 넘는 변수 (median probability model)
            final_mask = MIP_final > 0.5
        else:
            # FDR 기준 (원래 규칙)
            final_mask = Q2_final < Qpoint2

        final_indices = [stage2_input_vars[i] for i in np.where(final_mask)[0]]

        n_turns_scored += 1
        selection_counts[np.asarray(final_indices, dtype=int)] += 1

        print(f"--- Stage 2 Complete (turn={outer}): 최종 선택 {len(final_indices)}개 ---")
        if not final_indices:
            print("최종 선택된 변수가 없습니다.")
        else:
            print(", ".join(map(str, sorted(final_indices))))

        out_path = get_result_path(f"turn_{outer}_final_selection.tsv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("global_index\tQ2\tMIP\n")
            for i, gidx in enumerate(stage2_input_vars):
                is_selected = gidx in final_indices
                if is_selected:
                    q2 = Q2_final[i] if i < len(Q2_final) else np.nan
                    mip = MIP_final[i] if i < len(MIP_final) else np.nan
                    f.write(f"{gidx}\t{q2:.6f}\t{mip:.6f}\n")

    print("\n" + "="*50)
    print("=== FINAL SUMMARY ===")
    print("="*50)

    print("\nTotal partition visit counts over all turns:")
    for p_id, count in partition_visit_counts.items():
        print(f"  - Partition {p_id}: Visited {count} time(s)")

    final_vars_by_partition = {i: [] for i in range(1, partnumber + 1)}
    for var_idx, part_id in master_selection_map.items():
        final_vars_by_partition[part_id].append(var_idx)

    print("\nFinal state of Master Selection List:")
    for part_id, var_list in final_vars_by_partition.items():
        if var_list:
            print(f"  Partition {part_id}: {len(var_list)} vars -> {sorted(var_list)}")

    # ---- 턴 간 선택 빈도 집계 ----
    freq = selection_counts / n_turns_scored if n_turns_scored > 0 else np.zeros(LDataP)
    order = [int(j) for j in np.argsort(-selection_counts, kind="stable") if selection_counts[j] > 0]
    with open(os.path.join(out_dir, "selection_frequency.tsv"), "w", encoding="utf-8") as f:
        f.write("column_0based\tcolumn_1based\tcount\tfrequency\n")
        for j in order:
            f.write(f"{j}\t{j+1}\t{int(selection_counts[j])}\t{freq[j]:.6f}\n")

    selected = sorted(j for j in order if freq[j] >= freq_threshold)
    with open(os.path.join(out_dir, "final_selection.txt"), "w", encoding="utf-8") as f:
        f.write(f"# 선택 빈도 >= {freq_threshold} 인 변수 (X의 열 번호, 0부터 셈)\n")
        f.write(f"# 집계에 쓰인 턴 수: {n_turns_scored} / {OUTER_REPEATS}, 2단계 규칙: {stage2_rule}\n")
        f.write(" ".join(map(str, selected)) + "\n")

    print(f"\n턴 간 선택 빈도 >= {freq_threshold}: {len(selected)}개 -> {selected}")
    return {
        "selected": selected,
        "frequency": {j: float(freq[j]) for j in order},
        "n_turns_scored": int(n_turns_scored),
        "n_samples": int(DataNum),
        "n_features": int(LDataP),
        "partitions": int(partnumber),
        "master_list": sorted(int(k) for k in master_selection_map.keys()),
    }
