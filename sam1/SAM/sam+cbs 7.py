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

def main_hybrid():
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, maxpredictor
    global total_iteration, stepscale, warm, savestep, maxvar, vn
    global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue

    if not load_real_data():
        return

    with open(get_result_path("Select_hybrid.log"), "w", encoding="utf-8") as f:
        f.write("")

    # ===== 하이퍼파라미터 =====
    partnumber = 10
    Qpoint1 = 0.5
    Qpoint2 = 0.5
    mcmc_iterations_stage1 = 2000
    mcmc_burn_in_stage1 = 1000
    OUTER_REPEATS = 10
    EPS = 1e-9
    PIP_EPS = 1e-6
    N_RANDOM_TRIES = 1
    RANDOM_METHODS = ["SAM", "CBS", "SSVS"]
    RANDOM_WEIGHTS = [1, 1, 1]  # SAM/CBS/SSVS 동가중

    # ===== RNG (재현성: 환경변수 HYBRID_SEED로 제어) =====
    seed_env = os.environ.get("HYBRID_SEED")
    try:
        seed = int(seed_env) if seed_env is not None else None
    except Exception:
        seed = None
    rng = np.random.default_rng(seed)

    # ===== 유틸 =====
    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    print(f"Running with {partnumber} partitions, approx. {datapcad} vars per partition")

    def safe_logit(p):
        p = np.clip(p, PIP_EPS, 1.0 - PIP_EPS)
        return np.log(p / (1.0 - p))

    def pip_strength(pips, selected_idx):
        if pips is None or selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        return float(np.sum(safe_logit(pips[idx])))

    def fdr_strength(q2, selected_idx):
        if q2 is None or selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        return float(np.sum(1.0 - q2[idx]))

    def cv_strength_holdout(X_part, y, selected_idx):
        try:
            idx = np.asarray(selected_idx, dtype=int)
            if idx.size == 0:
                return float("-inf")
            X_sel = X_part[:, idx]
            n = X_sel.shape[0]
            if n < 6:
                return float("-inf")
            test_n = n // 3
            train_n = n - test_n
            perm = rng.permutation(n)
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
            if loc.size > 0:
                m[1 + loc] = 1
        return m

    def better_than(cand_tuple, best_tuple, eps=None):
        if eps is None:
            eps = EPS
        for a, b in zip(cand_tuple, best_tuple):
            if a > b + eps:
                return True
            if b > a + eps:
                return False
        return False

    def run_trial_with_method(method, parti, partition_DataX, partition_indices, sam_lite=False, init_loc=None):
        global DataP, DataX, maxpredictor, maxvar, vn
        global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue
        global total_iteration, stepscale, warm, savestep

        selected_global = []
        selected_loc = []
        pips = None
        S_post = S_pip = S_fdr = S_cv = float("-inf")
        method_name = method

        try:
            if method == "SAM":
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

                if sam_lite:
                    total_iteration = min(total_iteration, 40 * DataP)
                    warm = min(warm, 15 * DataP)
                    stepscale = 15
                    maxpredictor = min(20, DataP)
                    maxvar = maxpredictor

                if init_loc is not None:
                    init_loc = np.asarray(init_loc, dtype=int).ravel()
                    if init_loc.size > maxvar:
                        init_loc = init_loc[:maxvar]

                bestx = _mask_from_loc(init_loc, DataP)
                cor = np.zeros(DataP)
                modsave = np.zeros((maxvar + 1, DataP), dtype=int)
                fsave = np.full(maxvar + 1, 1e200)
                accept_loc = total_loc = 0.0
                bestvalue = 1e200

                Xg = sam_X
                y = DataY
                G = Xg.T @ Xg
                g = Xg.T @ y
                yty = float(y @ y)
                N = Xg.shape[0]
                Ptot = Xg.shape[1]

                import cost as _cost_mod
                _orig_cost_fn = _cost_mod.cost

                def _fast_cost(mask):
                    m = np.asarray(mask, dtype=int)
                    idx = np.flatnonzero(m)
                    dim = idx.size
                    if dim == 0:
                        return float('inf')
                    lam = float(_cost_mod.lambda_param)
                    a_ = float(_cost_mod.a)
                    b_ = float(_cost_mod.b)
                    vn0 = float(_cost_mod.vn)

                    Gss = G[np.ix_(idx, idx)]
                    Gss = 0.5 * (Gss + Gss.T)
                    temp = g[idx]
                    lamA = lam / (N + 1.0)
                    lamB = lam

                    jitter = 1e-10
                    tries = 0
                    while True:
                        A = Gss.copy()
                        B = Gss.copy()
                        d = np.arange(dim)
                        A[d, d] += lamA + jitter
                        B[d, d] += lamB + jitter
                        try:
                            LA = np.linalg.cholesky(A)
                            logdet1 = 2.0 * float(np.sum(np.log(np.diag(LA))))
                            z = np.linalg.solve(LA.T, np.linalg.solve(LA, temp))
                            LB = np.linalg.cholesky(B)
                            logdet2 = 2.0 * float(np.sum(np.log(np.diag(LB))))
                            break
                        except np.linalg.LinAlgError:
                            tries += 1
                            if tries > 6:
                                sA, logdet1 = np.linalg.slogdet(A)
                                sB, logdet2 = np.linalg.slogdet(B)
                                if sA <= 0 or sB <= 0:
                                    return float('inf')
                                z = np.linalg.solve(A, temp)
                                break
                            jitter *= 10.0

                    quad = float(temp @ z)
                    sigma2 = yty - (N / (N + 1.0)) * quad
                    if not np.isfinite(sigma2) or sigma2 <= 0:
                        sigma2 = 1e-12
                    nlogp = ((N * 0.5 + a_) * np.log(sigma2 + 2.0 * b_)
                             + dim * 0.5 * np.log(1.0 + N)
                             + 0.5 * (logdet1 - logdet2))
                    nlogp -= dim * np.log(vn0) + (Ptot - dim) * np.log(1.0 - vn0)
                    return float(nlogp)

                _cost_mod.cost = _fast_cost
                try:
                    initialize_all_globals()
                    with suppress_stdout():
                        samcfunction.samc(parti, 1.0, 5)
                        Fdr.FDR(parti)
                finally:
                    if _orig_cost_fn is None:
                        try:
                            delattr(_cost_mod, "cost")
                        except Exception:
                            pass
                    else:
                        _cost_mod.cost = _orig_cost_fn

                pips = np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None
                q2 = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None

                selected_loc = np.array([], dtype=int)
                if isinstance(bestx, np.ndarray) and bestx.shape[0] == DataP:
                    mask_no_intercept = (bestx[1:] != 0)
                    if np.any(mask_no_intercept):
                        selected_loc = np.where(mask_no_intercept)[0]

                if selected_loc.size == 0 and q2 is not None and q2.size == partition_DataX.shape[1]:
                    q2v = np.asarray(q2, dtype=float)
                    good = np.isfinite(q2v)
                    idx_q = np.where(good & (q2v < Qpoint1))[0]
                    if idx_q.size > 0:
                        selected_loc = idx_q

                if selected_loc.size == 0 and pips is not None and pips.size == partition_DataX.shape[1]:
                    pv = np.asarray(pips, dtype=float)
                    good = np.isfinite(pv)
                    idx_p = np.where(good & (pv > Qpoint1))[0]
                    if idx_p.size > 0:
                        selected_loc = idx_p

                if selected_loc is None or len(selected_loc) == 0:
                    k = max(1, min(3, maxvar, partition_DataX.shape[1]))
                    if q2 is not None and np.isfinite(q2).any():
                        selected_loc = np.argsort(q2)[:k]
                    elif pips is not None and np.isfinite(pips).any():
                        selected_loc = np.argsort(-pips)[:k]
                    elif init_loc is not None and len(init_loc) > 0:
                        selected_loc = np.asarray(init_loc, dtype=int)[:k]
                    else:
                        selected_loc = np.arange(k, dtype=int)

                selected_loc = np.asarray(selected_loc, dtype=int).ravel()
                selected_global = partition_indices[selected_loc]

                if selected_loc.size > 0:
                    mask = _mask_from_loc(selected_loc, DataP)
                    S_post = -float(_fast_cost(mask))
                else:
                    S_post = float("-inf")
                S_pip = pip_strength(pips, selected_loc)
                S_fdr = fdr_strength(q2, selected_loc)
                S_cv = cv_strength_holdout(partition_DataX, DataY, selected_loc)

            elif method in ("CBS", "SSVS"):
                p_part = partition_DataX.shape[1]
                pi = min(0.1, max(1e-3, maxvar / max(1, p_part)))
                phi_val = 1.0 if method == "CBS" else 0.0
                modeler = HybridCBS(
                    X=partition_DataX,
                    y=DataY,
                    phi=phi_val,
                    prior_inclusion_prob=pi,
                    use_bernoulli_prior=True,
                    shrinkage_lambda=0.2,
                )
                init_gamma = None
                if init_loc is not None:
                    loc = np.asarray(init_loc, dtype=int).ravel()
                    if loc.size > 0:
                        init_gamma = np.zeros(modeler.p, dtype=int)
                        init_gamma[loc] = 1

                res = modeler.run_mcmc(mcmc_iterations_stage1, mcmc_burn_in_stage1, init_gamma=init_gamma)
                samples = res['samples']
                pips = modeler.get_inclusion_probabilities(samples)

                best_lp = -np.inf
                best_gamma = None
                for g_ in samples:
                    lp = float(modeler.log_posterior_probability(g_))
                    if lp > best_lp:
                        best_lp = lp
                        best_gamma = np.asarray(g_, dtype=int)

                if best_gamma is not None and best_gamma.sum() > 0:
                    selected_loc = np.where(best_gamma != 0)[0]
                    S_post = float(best_lp)
                else:
                    selected_loc = np.array([], dtype=int)
                    S_post = float("-inf")

                selected_global = partition_indices[selected_loc]
                S_pip = pip_strength(pips, selected_loc) if pips is not None else float("-inf")
                S_fdr = float("-inf")
                S_cv = cv_strength_holdout(partition_DataX, DataY, selected_loc)

            else:
                method_name = str(method)

        except Exception as e:
            print(f"[WARN] run_trial_with_method({method_name}) failed: {e}")

        return (
            list(selected_global),
            list(selected_loc),
            pips,
            (S_post, S_pip, S_fdr, S_cv),
            {"S_post": S_post, "S_pip": S_pip, "S_fdr": S_fdr, "S_cv": S_cv},
            method_name
        )

    def run_trial_with_random_init(partition_DataX, partition_indices):
        num_vars = partition_DataX.shape[1]
        rand_k = int(rng.integers(1, num_vars + 1))
        selected_loc = rng.choice(num_vars, size=rand_k, replace=False)
        selected_global = partition_indices[selected_loc]
        S_cv = cv_strength_holdout(partition_DataX, DataY, selected_loc)
        return (
            selected_global.tolist(),
            selected_loc.tolist(),
            None,
            (float("-inf"), float("-inf"), float("-inf"), S_cv),
            {"S_post": float("-inf"), "S_pip": float("-inf"), "S_fdr": float("-inf"), "S_cv": S_cv},
            "RandomInit"
        )

    def map_global_to_local(global_seed, partition_indices):
        if not global_seed:
            return np.array([], dtype=int)
        pos = {int(g): i for i, g in enumerate(partition_indices)}
        loc = [pos[g] for g in map(int, global_seed) if int(g) in pos]
        return np.asarray(loc, dtype=int)

    def ssvs_warmstart(X_part):
        p_part = X_part.shape[1]
        if p_part <= 0:
            return np.array([], dtype=int)
        pi = min(0.1, max(1e-3, maxvar / max(1, p_part)))
        modeler = HybridCBS(
            X=X_part,
            y=DataY,
            phi=0.0,
            prior_inclusion_prob=pi,
            use_bernoulli_prior=True,
            shrinkage_lambda=0.2,
        )
        res = modeler.run_mcmc(400, 200, init_gamma=None)
        samples = res["samples"]

        best_lp = -np.inf
        best_gamma = None
        for g_ in samples:
            lp = float(modeler.log_posterior_probability(g_))
            if lp > best_lp:
                best_lp = lp
                best_gamma = np.asarray(g_, dtype=int)
        if best_gamma is not None and best_gamma.sum() > 0:
            return np.where(best_gamma != 0)[0]

        pips_ = modeler.get_inclusion_probabilities(samples)
        if pips_ is None or not np.isfinite(pips_).any():
            return np.array([], dtype=int)
        k = max(1, min(3, maxvar, p_part))
        return np.argsort(-pips_)[:k]

    def choose_visit(partnumber, outer, rng):
        strategies = np.array(['one', 'two', 'all'])
        probs = np.array([1/3, 1/3, 1/3], dtype=float)
        if partnumber < 2:
            strategies = np.array(['one', 'all'])
            probs = np.array([0.5, 0.5], dtype=float)
        choice = rng.choice(strategies, p=probs)

        if choice == 'one':
            visit = rng.choice(np.arange(1, partnumber + 1), size=1, replace=False)
            print(f"[Strategy] Visiting 1 random partition: {visit}")
            return visit

        if choice == 'two':
            visit = rng.choice(np.arange(1, partnumber + 1), size=2, replace=False)
            print(f"[Strategy] Visiting 2 random partitions: {visit}")
            return visit

        # choice == 'all' : 순서 편향 완화(outer 기반 회전 시작)
        base = np.arange(1, partnumber + 1)
        start = (outer - 1) % partnumber
        visit = np.roll(base, -start)
        print(f"[Strategy] Visiting all {partnumber} partitions in order (start={start+1}).")
        return visit

    # ================= 바깥 반복 =================
    global_warmstart = []
    for outer in range(1, OUTER_REPEATS + 1):
        print(f"\n##### OUTER {outer}/{OUTER_REPEATS} #####")

        visit = choose_visit(partnumber, outer, rng)
        selectid = []

        # -------- Stage 1: 파티션별 탐색 --------
        for parti in visit:
            current_parti = int(parti)
            print(f"\n=== Processing Partition {current_parti}/{partnumber} (outer={outer}) ===")

            partition_indices = np.arange(
                (current_parti - 1) * datapcad,
                min(current_parti * datapcad, LDataP)
            )
            partition_DataX = LDataX[:, partition_indices]

            overlap_loc = map_global_to_local(global_warmstart, partition_indices)

            ssvs_loc = np.array([], dtype=int)
            if outer >= 2 and overlap_loc.size == 0:
                try:
                    ssvs_loc = ssvs_warmstart(partition_DataX)
                except Exception:
                    ssvs_loc = np.array([], dtype=int)

            if overlap_loc.size > 0:
                init_seed = overlap_loc
                init_source = "WarmStart(overlap)"
            elif ssvs_loc.size > 0:
                init_seed = ssvs_loc
                init_source = "SSVS warmstart"
            else:
                r = run_trial_with_random_init(partition_DataX, partition_indices)
                best_selected_global, best_selected_loc, best_pips, best_tuple, best_comp, best_method = r
                init_seed = np.asarray(best_selected_loc, dtype=int)
                init_source = "RandomInit"

            if init_source != "RandomInit":
                best_selected_loc = init_seed.tolist()
                best_selected_global = partition_indices[init_seed].tolist()
                best_pips = None
                best_tuple = (
                    float("-inf"),
                    float("-inf"),
                    float("-inf"),
                    cv_strength_holdout(partition_DataX, DataY, init_seed)
                )
                best_comp = {"S_post": best_tuple[0], "S_pip": best_tuple[1],
                             "S_fdr": best_tuple[2], "S_cv": best_tuple[3]}
                best_method = init_source

            warmstart_loc = np.asarray(init_seed, dtype=int)

            print(f"  -> a1 init ({init_source}): "
                  f"selected={len(best_selected_global)}, "
                  f"S_post={best_comp.get('S_post'):.6f}, "
                  f"S_pip={best_comp.get('S_pip'):.6f}, "
                  f"S_fdr={best_comp.get('S_fdr'):.6f}, "
                  f"S_cv={best_comp.get('S_cv'):.6f}")

            for t in range(1, N_RANDOM_TRIES + 1):
                # 가중치 선택을 RNG로 일원화
                w = np.asarray(RANDOM_WEIGHTS, dtype=float)
                w = w / w.sum()
                method2 = str(rng.choice(np.asarray(RANDOM_METHODS, dtype=object), p=w))

                cand = run_trial_with_method(
                    method2,
                    current_parti,
                    partition_DataX,
                    partition_indices,
                    sam_lite=(method2 == "SAM"),
                    init_loc=warmstart_loc,
                )
                (cand_selected_global,
                 cand_selected_loc,
                 cand_pips,
                 cand_tuple,
                 cand_comp,
                 m2) = cand

                improved = better_than(cand_tuple, best_tuple, eps=EPS)
                verdict = ">> 갱신" if improved else "유지"
                print(f"    - a2 try {t:02d} ({m2}): "
                      f"S_post={cand_comp.get('S_post'):.6f}, "
                      f"S_pip={cand_comp.get('S_pip'):.6f}, "
                      f"S_fdr={cand_comp.get('S_fdr'):.6f}, "
                      f"S_cv={cand_comp.get('S_cv'):.6f}  {verdict}")

                if improved:
                    best_selected_global = cand_selected_global
                    best_selected_loc = cand_selected_loc
                    best_pips = cand_pips
                    best_tuple = cand_tuple
                    best_comp = cand_comp
                    best_method = m2
                    warmstart_loc = np.asarray(cand_selected_loc, dtype=int)

            print(f"  -> 최종 선택(Partition {current_parti}): {len(best_selected_global)}개 (method={best_method})")
            best_selected_global_sorted = sorted(map(int, best_selected_global))
            print(f"    [outer {outer}] partition {current_parti} | method={best_method} | n_selected={len(best_selected_global_sorted)}")
            if best_selected_global_sorted:
                print("    selected indices:", ", ".join(map(str, best_selected_global_sorted)))
            else:
                print("    selected indices: (없음)")
            selectid.extend(best_selected_global)

        # -------- Stage 1 집계 --------
        selectid = sorted(list(set(map(int, selectid))))
        print(f"\n--- Stage 1 Complete (outer={outer}): {len(selectid)} unique variables selected ---")

        # -------- Stage 2: SAM(+FDR) --------
        if not selectid:
            print("Stage 2: Stage 1에서 선택된 변수가 없습니다. 이 바깥 반복을 건너뜁니다.")
            global_warmstart = []
            continue

        DataX_final = LDataX[:, selectid]
        final_X = np.c_[np.ones(DataNum), DataX_final]

        DataP = final_X.shape[1]
        DataX = final_X
        total_iteration = 400 * DataP
        warm = 50 * DataP
        stepscale = 30
        savestep = max(1, DataP // 2)
        maxpredictor = min(45, DataP)
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0

        bestx = np.zeros(DataP, dtype=int)
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = total_loc = 0.0
        bestvalue = 1.200e200

        Xg = final_X
        y = DataY
        G = Xg.T @ Xg
        g = Xg.T @ y
        yty = float(y @ y)
        N = Xg.shape[0]
        Ptot = Xg.shape[1]

        import cost as _cost_mod
        _orig_cost_fn = _cost_mod.cost

        def _fast_cost(mask):
            m = np.asarray(mask, dtype=int)
            idx = np.flatnonzero(m); dim = idx.size
            if dim == 0:
                return float('inf')
            lam = float(_cost_mod.lambda_param); a_ = float(_cost_mod.a)
            b_ = float(_cost_mod.b); vn0 = float(_cost_mod.vn)
            Gss = G[np.ix_(idx, idx)]; Gss = 0.5 * (Gss + Gss.T)
            temp = g[idx]
            lamA = lam / (N + 1.0); lamB = lam
            jitter = 1e-10; tries = 0
            while True:
                A = Gss.copy(); B = Gss.copy()
                d = np.arange(dim); A[d,d] += lamA + jitter; B[d,d] += lamB + jitter
                try:
                    LA = np.linalg.cholesky(A); logdet1 = 2.0 * float(np.sum(np.log(np.diag(LA))))
                    z = np.linalg.solve(LA.T, np.linalg.solve(LA, temp))
                    LB = np.linalg.cholesky(B); logdet2 = 2.0 * float(np.sum(np.log(np.diag(LB))))
                    break
                except np.linalg.LinAlgError:
                    tries += 1
                    if tries > 6:
                        sA, logdet1 = np.linalg.slogdet(A); sB, logdet2 = np.linalg.slogdet(B)
                        if sA <= 0 or sB <= 0: return float('inf')
                        z = np.linalg.solve(A, temp); break
                jitter *= 10.0
            quad = float(temp @ z)
            sigma2 = yty - (N / (N + 1.0)) * quad
            if not np.isfinite(sigma2) or sigma2 <= 0: sigma2 = 1e-12
            nlogp = ((N * 0.5 + a_) * np.log(sigma2 + 2.0 * b_)
                     + dim * 0.5 * np.log(1.0 + N)
                     + 0.5 * (logdet1 - logdet2))
            nlogp -= dim * np.log(vn0) + (Ptot - dim) * np.log(1.0 - vn0)
            return float(nlogp)

        _cost_mod.cost = _fast_cost
        try:
            initialize_all_globals()
            with suppress_stdout():
                FINAL_PART_ID = 900 + outer
                samcfunction.samc(FINAL_PART_ID, 1.0, 5)
            sol_path = get_result_path(f"ee_part{FINAL_PART_ID}.sol")
            print(f"[DEBUG] after samc (outer={outer}): .sol exists? {os.path.exists(sol_path)} -> {sol_path}")
            with suppress_stdout():
                Fdr.FDR(FINAL_PART_ID)
        finally:
            _cost_mod.cost = _orig_cost_fn

        Q2_final = np.asarray(Fdr.Q2)[1:] if getattr(Fdr, "Q2", None) is not None else None
        pips_final = np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None
        if Q2_final is None:
            print("Stage 2: Q2 결과가 없어 최종 선택을 진행할 수 없습니다.")
            global_warmstart = []
            continue

        final_mask = Q2_final < Qpoint2
        final_indices = [selectid[i] for i in np.where(final_mask)[0]]

        print(f"--- Stage 2 Complete (outer={outer}): 최종 선택 {len(final_indices)}개 ---")
        if len(final_indices) == 0:
            print("최종 선택된 변수가 없습니다.")
        else:
            print(", ".join(map(str, sorted(final_indices))))

        sol_path = get_result_path(f"ee_part{FINAL_PART_ID}.sol")
        print("[DEBUG] Stage2 .sol exists?", os.path.exists(sol_path), "->", sol_path)
        print("[DEBUG] Q2_final stats:",
              "min=", np.nanmin(Q2_final), "median=", np.nanmedian(Q2_final), "mean=", np.nanmean(Q2_final))
        print("[DEBUG] #selected@", Qpoint2, "=", int(np.sum(Q2_final < Qpoint2)))

        out_path = get_result_path(f"stage2_final_selected_outer{outer}.tsv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("global_index\tQ2\tPIP\n")
            for i, gidx in enumerate(selectid):
                q2v = Q2_final[i] if i < len(Q2_final) else np.nan
                pipv = pips_final[i] if (pips_final is not None and i < len(pips_final)) else np.nan
                f.write(f"{gidx}\t{q2v:.6f}\t{('NA' if isinstance(pipv, float) and (np.isnan(pipv)) else (f'{pipv:.6f}' if isinstance(pipv, (float, np.floating)) else 'NA'))}\n")

        global_warmstart = list(map(int, final_indices))


if __name__ == "__main__":
    main_hybrid()
