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

# ===== 경로 설정 =====
DATA_Y_PATH = "C:/Users/julie/Desktop/SAMC/real/data/y1.txt"
DATA_X_PATH = "C:/Users/julie/Desktop/SAMC/real/data/X1.txt"
RESULT_DIR  = "C:/Users/julie/Desktop/SAMC/real/result_hybrid"

# ===== 외부 모듈 =====
import cost
import Fdr
import lib
import metropini2
import metmove2
import samcfunction
from HybridCBS_1 import HybridCBS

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
# 메인: 턴 기반 점진적 갱신 로직 (오류 수정 최종본)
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
    partnumber = 20 
    Qpoint1 = 0.7   
    Qpoint2_base = 0.7
    mcmc_iterations_stage1 = 1000
    mcmc_burn_in_stage1 = 500
    OUTER_REPEATS = 100               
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
            if n < 10: return float("-inf")
            # 5-fold CV
            k = 5
            fold_ids = np.random.permutation(n) % k
            mses = []
            for fold in range(k):
                tr = np.where(fold_ids != fold)[0]; te = np.where(fold_ids == fold)[0]
                Xtr = np.c_[np.ones(tr.size), X_sel[tr]]; ytr = y[tr]
                Xte = np.c_[np.ones(te.size), X_sel[te]]; yte = y[te]
                beta = np.linalg.lstsq(Xtr, ytr, rcond=None)[0]
                yhat = Xte @ beta
                mses.append(float(np.mean((yhat - yte)**2)))
            return -float(np.mean(mses))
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
                    total_iteration = max(total_iteration, 80 * DataP)
                    warm            = max(warm,            25 * DataP)
                    stepscale       = 20
                    maxpredictor    = min(35, DataP)
                    maxvar          = min(35, DataP)
                    init_loc = np.asarray(init_loc, dtype=int).ravel()
                    if init_loc.size > maxvar: init_loc = init_loc[:maxvar]
                bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue = _mask_from_loc(init_loc, DataP), np.zeros(DataP), np.zeros((maxvar + 1, DataP), dtype=int), np.full(maxvar + 1, 1e200), 0.0, 0.0, 1e200
                
                Xg = sam_X
                y = DataY
                N = Xg.shape[0]
                Ptot = Xg.shape[1]
                G = Xg.T @ Xg
                g = Xg.T @ y
                yty = float(y @ y)

                import cost as _cost_mod
                _orig_cost_fn = _cost_mod.cost
                def _fast_cost(mask):
                    m=np.asarray(mask,dtype=int);idx=np.flatnonzero(m);dim=idx.size;
                    if dim==0:return float('inf');
                    lam=float(_cost_mod.lambda_param);a=float(_cost_mod.a);b=float(_cost_mod.b);vn0=float(_cost_mod.vn);
                    Gss=G[np.ix_(idx,idx)];Gss=0.5*(Gss+Gss.T);temp=g[idx];lamA=lam/(N+1.0);lamB=lam;
                    jitter=1e-10;tries=0;
                    while True:
                        A=Gss.copy();B=Gss.copy();d=np.arange(dim);A[d,d]+=lamA+jitter;B[d,d]+=lamB+jitter;
                        try:
                            LA=np.linalg.cholesky(A);logdet1=2.0*float(np.sum(np.log(np.diag(LA))));z=np.linalg.solve(LA.T,np.linalg.solve(LA,temp));
                            LB=np.linalg.cholesky(B);logdet2=2.0*float(np.sum(np.log(np.diag(LB))));break;
                        except np.linalg.LinAlgError:
                            tries+=1;
                            if tries>6:sA,logdet1=np.linalg.slogdet(A);sB,logdet2=np.linalg.slogdet(B);
                            if sA<=0 or sB<=0:return float('inf');
                            z=np.linalg.solve(A,temp);break;
                            jitter*=10.0;
                    quad=float(temp@z);sigma2=yty-(N/(N+1.0))*quad;
                    if not np.isfinite(sigma2)or sigma2<=0:sigma2=1e-12;
                    nlogp=((N*0.5+a)*np.log(sigma2+2.0*b)+dim*0.5*np.log(1.0+N)+0.5*(logdet1-logdet2));
                    nlogp-=dim*np.log(vn0)+(Ptot-dim)*np.log(1.0-vn0);
                    return float(nlogp);
                _cost_mod.cost=_fast_cost
                try:
                    initialize_all_globals();
                    with suppress_stdout(): samcfunction.samc(parti, 1.0, 5); Fdr.FDR(parti);
                finally:
                    if _orig_cost_fn is None:
                        try: delattr(_cost_mod, "cost")
                        except Exception: pass
                    else: _cost_mod.cost = _orig_cost_fn
                pips, q2, selected_loc = (np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None), (np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None), np.array([], dtype=int)
                if isinstance(bestx, np.ndarray) and bestx.shape[0] == DataP:
                    mask_no_intercept = (bestx[1:] != 0)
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
                def safe_log(x, eps=1e-10):
                    x = np.clip(x, eps, None)
                    return np.log(x)

                # --- PIP/FDR 안전 계산 (log overflow 방지) ---
                pip_safe = np.asarray(pips, dtype=float) if pips is not None else None
                fdr_safe = np.asarray(q2, dtype=float) if 'q2' in locals() and q2 is not None else None

                if pip_safe is not None and pip_safe.size > 0:
                    pip_safe = np.clip(pip_safe, 1e-6, 1 - 1e-6)
                    S_pip = float(np.sum(safe_log(pip_safe / (1 - pip_safe))))
                else:
                    S_pip = float("-inf")

                if fdr_safe is not None and fdr_safe.size > 0:
                    fdr_safe = np.clip(fdr_safe, 0, 1)
                    S_fdr = float(np.sum(1.0 - fdr_safe))
                else:
                    S_fdr = float("-inf")

                S_post, S_pip, S_fdr, S_cv = (-float(_fast_cost(_mask_from_loc(selected_loc, DataP))) if selected_loc.size > 0 else float("-inf")), pip_strength(pips, selected_loc), fdr_strength(q2, selected_loc), cv_strength_holdout(partition_DataX, DataY, selected_loc)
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
        except Exception as e:
            print(f"[WARN] {method_name} failed once ({str(e)[:80]})")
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
    partition_visit_counts = {i: 0 for i in range(1, partnumber + 1)}

    for outer in range(1, OUTER_REPEATS + 1):
        Qpoint2 = max(0.5, Qpoint2_base - 0.01 * outer)
        print(f"\n##### TURN {outer}/{OUTER_REPEATS} (Qpoint2={Qpoint2:.2f}) #####")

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
            boundary_jitter = int(0.2 * datapcad)
            offset = 0 if outer == 1 else np.random.randint(-boundary_jitter, boundary_jitter+1)
            start = max(0, (current_parti - 1) * datapcad + offset)
            end = min(start + datapcad, LDataP)
            partition_indices = np.arange(start, end)
            partition_DataX = LDataX[:, partition_indices]
            partition_indices = np.arange(start, end)
            partition_DataX = LDataX[:, partition_indices]

            # 경계 디버깅용 로그
            if outer == 1 and current_parti <= 3:
                print(f"    [DEBUG] Partition {current_parti}: cols {start}-{end-1} ({len(partition_indices)} vars)")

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
            if init_seed is None or len(init_seed) == 0:
                num_vars = partition_DataX.shape[1]
                if num_vars > 0:
                    rand_k = np.random.randint(1, min(5, num_vars))  # 0~2개 랜덤 선택
                    init_seed = np.random.choice(num_vars, rand_k, replace=False)
                    init_source += " + RandomWarm"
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
        
        Xg, y, N, Ptot = final_X, DataY, final_X.shape[0], final_X.shape[1]
        G, g, yty = Xg.T @ Xg, Xg.T @ y, float(y @ y)
        
        import cost as _cost_mod
        _orig_cost_fn = _cost_mod.cost
        def _fast_cost(mask):
            m=np.asarray(mask,dtype=int);idx=np.flatnonzero(m);dim=idx.size;
            if dim==0:return float('inf');
            lam=float(_cost_mod.lambda_param);a=float(_cost_mod.a);b=float(_cost_mod.b);vn0=float(_cost_mod.vn);
            Gss=G[np.ix_(idx,idx)];Gss=0.5*(Gss+Gss.T);temp=g[idx];lamA=lam/(N+1.0);lamB=lam;
            jitter=1e-10;tries=0;
            while True:
                A=Gss.copy();B=Gss.copy();d=np.arange(dim);A[d,d]+=lamA+jitter;B[d,d]+=lamB+jitter;
                try:
                    LA=np.linalg.cholesky(A);logdet1=2.0*float(np.sum(np.log(np.diag(LA))));z=np.linalg.solve(LA.T,np.linalg.solve(LA,temp));
                    LB=np.linalg.cholesky(B);logdet2=2.0*float(np.sum(np.log(np.diag(LB))));break;
                except np.linalg.LinAlgError:
                    tries+=1;
                    if tries>6:sA,logdet1=np.linalg.slogdet(A);sB,logdet2=np.linalg.slogdet(B);
                    if sA<=0 or sB<=0:return float('inf');
                    z=np.linalg.solve(A,temp);break;
                    jitter*=10.0;
            quad=float(temp@z);sigma2=yty-(N/(N+1.0))*quad;
            if not np.isfinite(sigma2)or sigma2<=0:sigma2=1e-12;
            nlogp=((N*0.5+a)*np.log(sigma2+2.0*b)+dim*0.5*np.log(1.0+N)+0.5*(logdet1-logdet2));
            nlogp-=dim*np.log(vn0)+(Ptot-dim)*np.log(1.0-vn0);
            return float(nlogp);
        _cost_mod.cost=_fast_cost
        
        try:
            initialize_all_globals()
            FINAL_PART_ID = 900 + outer
            with suppress_stdout():
                samcfunction.samc(FINAL_PART_ID, 1.0, 5)
                Fdr.FDR(FINAL_PART_ID)
            if getattr(Fdr, "Q2", None) is not None:
                Fdr.Q2 = np.nan_to_num(np.asarray(Fdr.Q2), nan=1.0, posinf=1.0, neginf=0.0)
        finally:
            _cost_mod.cost = _orig_cost_fn

        Q2_final = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None
        if Q2_final is None:
            print("Stage 2: Q2 calculation failed. Skipping final selection for this turn.")
            continue
        
        pips_final = np.asarray(getattr(Fdr, "datap", None))[1:] if getattr(Fdr, "datap", None) is not None else None

        # 보정 임계
        pip_thr = 0.50
        q2_thr  = Qpoint2  # 위에서 어닐링된 값 사용

        cands = []
        for i, gidx in enumerate(stage2_input_vars):
            q2_ok  = (Q2_final[i] < q2_thr)
            pip_ok = (pips_final is not None and np.isfinite(pips_final[i]) and pips_final[i] > pip_thr)
            # 둘 중 하나 만족 + 간단 CV 재평가(안정성)
            take = q2_ok or pip_ok
            if take:
                cands.append(gidx)

        # 너무 많으면 CV로 상위 k만(예: 30개 제한)
        MAX_KEEP = 30
        if len(cands) > MAX_KEEP:
            Xc = LDataX[:, cands]
            # 간단 CV 점수로 정렬
            scores = []
            for j in range(len(cands)):
                scores.append(cv_strength_holdout(Xc, DataY, [j]))
            order = np.argsort(scores)[::-1]
            cands = [cands[j] for j in order[:MAX_KEEP]]

        final_indices = sorted(cands)

        print(f"--- Stage 2 Complete (turn={outer}): 최종 선택 {len(final_indices)}개 ---")
        if not final_indices:
            print("최종 선택된 변수가 없습니다.")
        else:
            print(", ".join(map(str, sorted(final_indices))))

        out_path = get_result_path(f"turn_{outer}_final_selection.tsv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("global_index\tQ2\n")
            for i, gidx in enumerate(stage2_input_vars):
                is_selected = gidx in final_indices
                if is_selected:
                    q2 = Q2_final[i] if i < len(Q2_final) else np.nan
                    f.write(f"{gidx}\t{q2:.6f}\n")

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


if __name__ == "__main__":
    main_hybrid()