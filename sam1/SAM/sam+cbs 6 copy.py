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
    partnumber = 10 # 파티션 수
    Qpoint1 = 0.5   
    Qpoint2 = 0.5   # 최종: SAM Q2 < Qpoint2
    mcmc_iterations_stage1 = 2000
    mcmc_burn_in_stage1 = 1000
    OUTER_REPEATS = 100                 # ← k값 (전체 반복 수)
    PARTITION_WITH_REPLACEMENT = True      # False면 비복원 무작위 순서, True 면 무작위
    EPS = 1e-9 

    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    print(f"Running with {partnumber} partitions, approx. {datapcad} vars per partition")

    def pip_strength(pips, selected_idx):
        """pips: 1D ndarray, selected_idx: 정수 인덱스 ndarray/list"""
        if pips is None:
            return float("-inf")
        if selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        p = pips[idx]
        return float(np.sum(safe_logit(p)))  # 값이 클수록 강함

    # ❷ FDR 강도: 동일하게 정수 인덱스 배열로 처리
    def fdr_strength(q2, selected_idx):
        """q2: 1D ndarray, selected_idx: 정수 인덱스 ndarray/list"""
        if q2 is None:
            return float("-inf")
        if selected_idx is None:
            return float("-inf")
        idx = np.asarray(selected_idx, dtype=int)
        if idx.size == 0:
            return float("-inf")
        return float(np.sum(1.0 - q2[idx]))

    # ❸ 간이 CV 강도(holdout): 정수 인덱스 사용
    def cv_strength_holdout(X_part, y, selected_idx):
        """intercept + 선택열로 OLS, -MSE 반환(클수록 좋음)"""
        try:
            idx = np.asarray(selected_idx, dtype=int)
            if idx.size == 0:
                return float("-inf")
            X_sel = X_part[:, idx]
            n = X_sel.shape[0]
            if n < 6:  # 표본 너무 작으면 스킵
                return float("-inf")
            # 2:1 분할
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
        """
        SAM용 초기 마스크 생성.
        loc_idx: 파티션 '로컬' 인덱스 리스트/ndarray (절편 제외)
        p_with_intercept: 절편 포함 차원(= 1 + 파티션 변수 개수)
        """
        m = np.zeros(p_with_intercept, dtype=int)
        m[0] = 1  # intercept 항상 포함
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
        """
        method로 1회 탐색 실행 → 선택·PIP·평가 지표 반환
        반환: (selected_global, selected_loc, pips_arr, score_tuple, components_dict, method_name)
        """
        global DataP, DataX, maxpredictor, maxvar, vn
        global bestx, cor, modsave, fsave, accept_loc, total_loc, bestvalue
        global total_iteration, stepscale, warm, savestep

        # -------- 안전한 기본값 초기화 --------
        selected_global = []
        selected_loc    = []
        pips            = None
        S_post = S_pip = S_fdr = S_cv = float("-inf")
        method_name     = method  # 그대로 되돌려줌

        try:
            if method == "SAM":
                sam_X = np.c_[np.ones(DataNum), partition_DataX]

                # SAM 파라미터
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
                    warm            = min(warm,            15 * DataP)
                    stepscale       = 15
                    maxpredictor    = min(20, DataP)
                    maxvar          = maxpredictor

                # 워밍스타트 크기 안전장치(권장)
                if init_loc is not None:
                    init_loc = np.asarray(init_loc, dtype=int).ravel()
                    if init_loc.size > maxvar:
                        init_loc = init_loc[:maxvar]

                # 초기화(워밍스타트 적용)
                bestx = _mask_from_loc(init_loc, DataP)
                cor = np.zeros(DataP)
                modsave = np.zeros((maxvar + 1, DataP), dtype=int)
                fsave = np.full(maxvar + 1, 1e200)
                accept_loc = total_loc = 0.0
                bestvalue = 1e200

                # Gram/cost 패치
                Xg  = sam_X
                y   = DataY
                G   = Xg.T @ Xg
                g   = Xg.T @ y
                yty = float(y @ y)
                N   = Xg.shape[0]
                Ptot = Xg.shape[1]

                import cost as _cost_mod
                _orig_cost_fn = _cost_mod.cost

                def _fast_cost(mask):
                    m = np.asarray(mask, dtype=int)
                    idx = np.flatnonzero(m)
                    dim = idx.size
                    if dim == 0:
                        return float('inf')  # 빈 모델은 큰 페널티

                    # 모듈 파라미터
                    lam = float(_cost_mod.lambda_param)
                    a   = float(_cost_mod.a)
                    b   = float(_cost_mod.b)
                    vn0 = float(_cost_mod.vn)

                    # 부분 그람/벡터
                    Gss  = G[np.ix_(idx, idx)]
                    Gss  = 0.5 * (Gss + Gss.T)          # 수치적 대칭화
                    temp = g[idx]

                    # 기본 릿지
                    lamA = lam / (N + 1.0)
                    lamB = lam

                    # 가변 지터로 SPD 확보
                    jitter = 1e-10
                    tries = 0
                    while True:
                        A = Gss.copy()
                        B = Gss.copy()
                        d = np.arange(dim)
                        A[d, d] += lamA + jitter
                        B[d, d] += lamB + jitter

                        try:
                            # A
                            LA = np.linalg.cholesky(A)
                            logdet1 = 2.0 * float(np.sum(np.log(np.diag(LA))))
                            z = np.linalg.solve(LA.T, np.linalg.solve(LA, temp))
                            # B
                            LB = np.linalg.cholesky(B)
                            logdet2 = 2.0 * float(np.sum(np.log(np.diag(LB))))
                            break
                        except np.linalg.LinAlgError:
                            tries += 1
                            if tries > 6:
                                # 최후 폴백: slogdet + direct solve (여기서도 실패하면 inf)
                                sA, logdet1 = np.linalg.slogdet(A)
                                sB, logdet2 = np.linalg.slogdet(B)
                                if sA <= 0 or sB <= 0:
                                    return float('inf')
                                # A는 SPD 보장을 못하지만, 수치적으로는 풀어봄
                                z = np.linalg.solve(A, temp)
                                break
                            jitter *= 10.0  # 지터 증폭 후 재시도

                    quad   = float(temp @ z)
                    sigma2 = yty - (N / (N + 1.0)) * quad
                    if not np.isfinite(sigma2) or sigma2 <= 0:
                        sigma2 = 1e-12

                    nlogp = ((N * 0.5 + a) * np.log(sigma2 + 2.0 * b)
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
                    # 원복도 안전하게
                    if _orig_cost_fn is None:
                        # 원래 없던 경우: 있으면 지우고, 없으면 무시
                        try:
                            delattr(_cost_mod, "cost")
                        except Exception:
                            pass
                    else:
                        _cost_mod.cost = _orig_cost_fn


                # 결과 추출
                pips = np.asarray(Fdr.datap)[1:] if getattr(Fdr, "datap", None) is not None else None
                q2   = np.asarray(Fdr.Q2)[1:]    if getattr(Fdr, "Q2",    None) is not None else None

                # 0) MAP 기반 선택: bestx 우선 사용
                selected_loc = np.array([], dtype=int)
                if isinstance(bestx, np.ndarray) and bestx.shape[0] == DataP:
                    mask_no_intercept = (bestx[1:] != 0)   # 절편 제외
                    if np.any(mask_no_intercept):
                        selected_loc = np.where(mask_no_intercept)[0]

                # 1) Q2 기준(우선) — MAP이 비었을 때만
                if selected_loc.size == 0 and q2 is not None and q2.size == partition_DataX.shape[1]:
                    q2v = np.asarray(q2, dtype=float)
                    good = np.isfinite(q2v)
                    idx_q = np.where(good & (q2v < Qpoint1))[0]
                    if idx_q.size > 0:
                        selected_loc = idx_q

                # 2) PIP 폴백 — 여전히 비면
                if selected_loc.size == 0 and pips is not None and pips.size == partition_DataX.shape[1]:
                    pv = np.asarray(pips, dtype=float)
                    good = np.isfinite(pv)
                    idx_p = np.where(good & (pv > Qpoint1))[0]
                    if idx_p.size > 0:
                        selected_loc = idx_p

                # 3) 최후 폴백 — 그래도 비면 top-k 또는 워밍스타트/첫 변수
                if selected_loc is None or len(selected_loc) == 0:
                    k = max(1, min(3, maxvar, partition_DataX.shape[1]))
                    # q2 우선 → pips → warm start → 첫 변수
                    if q2 is not None and np.isfinite(q2).any():
                        selected_loc = np.argsort(q2)[:k]           # Q2 작을수록 우수
                    elif pips is not None and np.isfinite(pips).any():
                        selected_loc = np.argsort(-pips)[:k]        # PIP 클수록 우수
                    elif init_loc is not None and len(init_loc) > 0:
                        selected_loc = np.asarray(init_loc, dtype=int)[:k]
                    else:
                        selected_loc = np.arange(k, dtype=int)

                # [중요] 전역 인덱스 세팅(누락 방지)
                selected_loc = np.asarray(selected_loc, dtype=int).ravel()
                selected_global = partition_indices[selected_loc]

                # 점수 계산(기존 그대로)
                if selected_loc.size > 0:
                    mask = _mask_from_loc(selected_loc, DataP)
                    S_post = -float(_fast_cost(mask))
                else:
                    S_post = float("-inf")
                S_pip = pip_strength(pips, selected_loc)
                S_fdr = fdr_strength(q2, selected_loc)
                S_cv  = cv_strength_holdout(partition_DataX, DataY, selected_loc)

            elif method in ("CBS", "SSVS"):
                p_part = partition_DataX.shape[1]
                # 기대 선택수 ~ maxvar 를 기준으로 희소 prior 설정
                pi = min(0.1, max(1e-3, maxvar / max(1, p_part)))  # 예: p_part=100, maxvar=20 -> pi<=0.1
                phi_val = 1.0 if method == "CBS" else 0.0
                modeler = HybridCBS(
                    X=partition_DataX,
                    y=DataY,
                    phi=phi_val,
                    prior_inclusion_prob=pi,
                    use_bernoulli_prior=True,
                    shrinkage_lambda=0.2,  # 제안: 0.2로 상향해 CBS 제안이 과하게 확장되지 않게
                )
                # 워밍스타트: init_gamma 생성
                init_gamma = None
                if init_loc is not None:
                    loc = np.asarray(init_loc, dtype=int).ravel()
                    if loc.size > 0:
                        init_gamma = np.zeros(modeler.p, dtype=int)
                        init_gamma[loc] = 1

                res = modeler.run_mcmc(mcmc_iterations_stage1, mcmc_burn_in_stage1, init_gamma=init_gamma)
                samples = res['samples']
                pips = modeler.get_inclusion_probabilities(samples)

                # MAP 샘플 선택
                best_lp = -np.inf
                best_gamma = None
                for g in samples:
                    lp = float(modeler.log_posterior_probability(g))
                    if lp > best_lp:
                        best_lp = lp
                        best_gamma = np.asarray(g, dtype=int)

                if best_gamma is not None and best_gamma.sum() > 0:
                    selected_loc = np.where(best_gamma != 0)[0]
                    S_post = float(best_lp)
                else:
                    selected_loc = np.array([], dtype=int)
                    S_post = float("-inf")

                selected_global = partition_indices[selected_loc]
                S_pip = pip_strength(pips, selected_loc) if pips is not None else float("-inf")
                S_fdr = float("-inf")
                S_cv  = cv_strength_holdout(partition_DataX, DataY, selected_loc)


            else:
                # 미정의 메서드명 보호
                method_name = str(method)
                # 기본값 유지 (빈 선택)

        except Exception as e:
            # 예외 시에도 로컬 변수는 존재하므로 안전하게 반환
            print(f"[WARN] run_trial_with_method({method_name}) failed: {e}")

        # -------- 단일 반환(항상 정의된 변수 사용) --------
        return (
            list(selected_global),
            list(selected_loc),
            pips,
            (S_post, S_pip, S_fdr, S_cv),
            {"S_post": S_post, "S_pip": S_pip, "S_fdr": S_fdr, "S_cv": S_cv},
            method_name
        )



    def run_trial_with_random_init(partition_DataX, partition_indices):
        """초기 랜덤 선택 (a1 역할) — 로컬 인덱스도 함께 반환"""
        num_vars = partition_DataX.shape[1]
        rand_k = np.random.randint(1, num_vars + 1)  # 최소 1개
        selected_loc = np.random.choice(num_vars, rand_k, replace=False)
        selected_global = partition_indices[selected_loc]
        S_cv = cv_strength_holdout(partition_DataX, DataY, selected_loc)

        return (
            selected_global.tolist(),   # [0] 전역 인덱스
            selected_loc.tolist(),      # [1] 로컬 인덱스  <-- 추가됨
            None,                       # [2] pips 없음
            (float("-inf"), float("-inf"), float("-inf"), S_cv),  # [3] score tuple
            {"S_post": float("-inf"), "S_pip": float("-inf"), "S_fdr": float("-inf"), "S_cv": S_cv},  # [4] comp
            "RandomInit"               # [5] method name
        )

    # ---------------- Stage 1: 파티션별 반복 탐색 (a1/a2, 다중 기준) ----------------
    selectid = []
    
    # 설정
    INITIAL_METHOD = []                      # a1: "SAM"|"CBS"|"SSVS"
    N_RANDOM_TRIES = 1                         # a2 반복 횟수
    EPS = 1e-9                                  # 동점 허용 오차
    PIP_EPS = 1e-6                              # PIP logit 안정화 클리핑

    RANDOM_METHODS  = ["SAM", "CBS", "SSVS"]
    RANDOM_WEIGHTS  = [1, 1, 1]
    # 설정
    EPS = 1e-9
    PIP_EPS = 1e-6
    N_RANDOM_TRIES = 1
    WRITE_STAGE2_FILES = False

    # 점수 유틸
    def safe_logit(p):
        p = np.clip(p, PIP_EPS, 1.0 - PIP_EPS)  
        return np.log(p / (1.0 - p))
    
    def map_global_to_local(global_seed, partition_indices):
        """이전 반복에서 얻은 전역 인덱스들(global_seed)을
        현재 파티션의 로컬 인덱스(np.int 배열)로 변환"""
        if not global_seed:
            return np.array([], dtype=int)
        pos = {int(g): i for i, g in enumerate(partition_indices)}
        loc = [pos[g] for g in map(int, global_seed) if int(g) in pos]
        return np.asarray(loc, dtype=int)

    
    def select_by_bayes_mfdr(pips, alpha, max_k=None):
        if pips is None or len(pips) == 0:
            return np.array([], dtype=int)
        p = np.asarray(pips, dtype=float)
        good = np.isfinite(p)
        if not np.any(good):
            return np.array([], dtype=int)
        idx = np.where(good)[0]
        p = p[idx]
        order = np.argsort(-p)              # 내림차순
        p_sorted = p[order]
        cum_lfdr = np.cumsum(1.0 - p_sorted) / np.arange(1, p_sorted.size + 1)
        ok = np.where(cum_lfdr <= float(alpha))[0]
        if ok.size == 0:
            return np.array([], dtype=int)
        k = int(ok[-1]) + 1
        if max_k is not None:
            k = min(k, int(max_k))
        chosen = order[:k]
        return idx[chosen]

    def ssvs_warmstart(X_part):
        """겹치는 변수가 없을 때, SSVS를 짧게 돌려 초깃값(로컬 인덱스) 생성"""
        p_part = X_part.shape[1]
        if p_part <= 0:
            return np.array([], dtype=int)

        # 희소 prior (maxvar 기준) + SSVS(φ=0)
        pi = min(0.1, max(1e-3, maxvar / max(1, p_part)))
        modeler = HybridCBS(
            X=X_part,
            y=DataY,
            phi=0.0,  # SSVS
            prior_inclusion_prob=pi,
            use_bernoulli_prior=True,
            shrinkage_lambda=0.2,
        )
        # 가볍게: 400 iter / 200 burn-in (원하시면 조절)
        res = modeler.run_mcmc(400, 200, init_gamma=None)
        samples = res["samples"]

        # 1순위: MAP 샘플
        best_lp = -np.inf
        best_gamma = None
        for g in samples:
            lp = float(modeler.log_posterior_probability(g))
            if lp > best_lp:
                best_lp = lp
                best_gamma = np.asarray(g, dtype=int)
        if best_gamma is not None and best_gamma.sum() > 0:
            return np.where(best_gamma != 0)[0]

        # 2순위: PIP 상위 k개
        pips = modeler.get_inclusion_probabilities(samples)
        if pips is None or not np.isfinite(pips).any():
            return np.array([], dtype=int)
        k = max(1, min(3, maxvar, p_part))
        return np.argsort(-pips)[:k]


        # ================= 바깥 반복: k회 =================
    global_warmstart = []  # 전역 인덱스 기준의 초깃값(이전 반복의 최종 선택 결과)

    for outer in range(1, OUTER_REPEATS + 1):
        print(f"\n##### OUTER {outer}/{OUTER_REPEATS} #####")

        # 방문 순서 만들기: 균등무작위
        if PARTITION_WITH_REPLACEMENT:
            visit = np.random.choice(np.arange(1, partnumber + 1), size=partnumber, replace=True)
        else:
            visit = np.random.permutation(np.arange(1, partnumber + 1))

        selectid = []  # 이번 바깥 반복에서의 Stage1 누적 선택(전역 인덱스)

        # -------- Stage 1: 파티션별 탐색 --------
        for parti in visit:
            current_parti = int(parti)
            print(f"\n=== Processing Partition {current_parti}/{partnumber} (outer={outer}) ===")

            partition_indices = np.arange(
                (current_parti - 1) * datapcad,
                min(current_parti * datapcad, LDataP)
            )
            partition_DataX = LDataX[:, partition_indices]

            # (a1) 랜덤 변수 선택으로 초기 해 구성 (그대로 유지)
            # ---- 초기 시드 결정(겹침 → SSVS → 랜덤) ----
            overlap_loc = map_global_to_local(global_warmstart, partition_indices)

            ssvs_loc = np.array([], dtype=int)
            if outer >= 2 and overlap_loc.size == 0:
                try:
                    ssvs_loc = ssvs_warmstart(partition_DataX)  # 겹침 없으면 SSVS로 초기 시드
                except Exception:
                    ssvs_loc = np.array([], dtype=int)

            if overlap_loc.size > 0:
                init_seed = overlap_loc
                init_source = "WarmStart(overlap)"
            elif ssvs_loc.size > 0:
                init_seed = ssvs_loc
                init_source = "SSVS warmstart"
            else:
                # 마지막 폴백: 랜덤
                r = run_trial_with_random_init(partition_DataX, partition_indices)
                best_selected_global, best_selected_loc, best_pips, best_tuple, best_comp, best_method = r
                init_seed = np.asarray(best_selected_loc, dtype=int)
                init_source = "RandomInit"

            # 초기 상태 설정(초깃값 기반으로 best_* 셋업)
            if init_source != "RandomInit":
                # RandomInit을 호출하지 않은 경우, init_seed로 초깃값 상태를 직접 만들어 둡니다.
                best_selected_loc = init_seed.tolist()
                best_selected_global = partition_indices[init_seed].tolist()
                best_pips = None
                best_tuple = (
                    float("-inf"),                      # S_post
                    float("-inf"),                      # S_pip
                    float("-inf"),                      # S_fdr
                    cv_strength_holdout(partition_DataX, DataY, init_seed)  # S_cv 대략 평가
                )
                best_comp = {"S_post": best_tuple[0], "S_pip": best_tuple[1],
                            "S_fdr": best_tuple[2], "S_cv": best_tuple[3]}
                best_method = init_source

            # 워밍스타트는 위에서 결정된 init_seed로 통일
            warmstart_loc = np.asarray(init_seed, dtype=int)

            print(f"  -> a1 init ({init_source}): "
                f"selected={len(best_selected_global)}, "
                f"S_post={best_comp.get('S_post'):.6f}, "
                f"S_pip={best_comp.get('S_pip'):.6f}, "
                f"S_fdr={best_comp.get('S_fdr'):.6f}, "
                f"S_cv={best_comp.get('S_cv'):.6f}")

            # (a2) 시도들에서는 반드시 warmstart_loc을 init_loc으로 넘깁니다.
            for t in range(1, N_RANDOM_TRIES + 1):
                method2 = random.choices(RANDOM_METHODS, weights=RANDOM_WEIGHTS, k=1)[0]
                cand = run_trial_with_method(
                    method2,
                    current_parti,
                    partition_DataX,
                    partition_indices,
                    sam_lite=(method2 == "SAM"),
                    init_loc=warmstart_loc,   # ★ 항상 여기서는 warmstart_loc 사용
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
                    best_selected_loc    = cand_selected_loc
                    best_pips            = cand_pips
                    best_tuple           = cand_tuple
                    best_comp            = cand_comp
                    best_method          = m2
                    warmstart_loc        = np.asarray(cand_selected_loc, dtype=int)  # 다음 시도의 초깃값 갱신

            # 파티션 결과 요약 및 누적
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

        # -------- Stage 2: SAM(+FDR) 최종 임계 선택 --------
        if not selectid:
            print("Stage 2: Stage 1에서 선택된 변수가 없습니다. 이 바깥 반복을 건너뜁니다.")
            global_warmstart = []  # 다음 반복에 줄 게 없으면 비움
            continue

        # 선택된 변수 서브매트릭스 구성
        DataX_final = LDataX[:, selectid]
        final_X = np.c_[np.ones(DataNum), DataX_final]

        # SAM 파라미터 세팅
        DataP = final_X.shape[1]
        DataX = final_X
        total_iteration = 400 * DataP
        warm = 50 * DataP
        stepscale = 30
        savestep = max(1, DataP // 2)
        maxpredictor = min(45, DataP)
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.75) if DataP > 0 else 1.0

        # 버퍼 초기화
        bestx = np.zeros(DataP, dtype=int)
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = total_loc = 0.0
        bestvalue = 1.200e200

        # Gram + 빠른 cost 패치
        Xg  = final_X
        y   = DataY
        G   = Xg.T @ Xg
        g   = Xg.T @ y
        yty = float(y @ y)
        N   = Xg.shape[0]
        Ptot = Xg.shape[1]

        import cost as _cost_mod
        _orig_cost_fn = _cost_mod.cost

        def _fast_cost(mask):
            m = np.asarray(mask, dtype=int)
            idx = np.flatnonzero(m); dim = idx.size
            if dim == 0:
                return float('inf')
            lam = float(_cost_mod.lambda_param); a = float(_cost_mod.a)
            b = float(_cost_mod.b); vn0 = float(_cost_mod.vn)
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
            nlogp = ((N * 0.5 + a) * np.log(sigma2 + 2.0 * b)
                     + dim * 0.5 * np.log(1.0 + N)
                     + 0.5 * (logdet1 - logdet2))
            nlogp -= dim * np.log(vn0) + (Ptot - dim) * np.log(1.0 - vn0)
            return float(nlogp)

        _cost_mod.cost = _fast_cost
        try:
            initialize_all_globals()
            with suppress_stdout():
                FINAL_PART_ID = 900 + outer   # 바깥 반복마다 다른 ID로 파일 충돌 방지
                samcfunction.samc(FINAL_PART_ID, 1.0, 5)
            sol_path = get_result_path(f"ee_part{FINAL_PART_ID}.sol")
            print(f"[DEBUG] after samc (outer={outer}): .sol exists? {os.path.exists(sol_path)} -> {sol_path}")
            with suppress_stdout():
                Fdr.FDR(FINAL_PART_ID)
        finally:
            _cost_mod.cost = _orig_cost_fn

        # Q2 기준으로 최종 선택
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

        # Stage 2 직후, .sol 읽힌 여부를 빠르게 확인
        sol_path = get_result_path(f"ee_part{FINAL_PART_ID}.sol")
        print("[DEBUG] Stage2 .sol exists?", os.path.exists(sol_path), "->", sol_path)
        print("[DEBUG] Q2_final stats:",
            "min=", np.nanmin(Q2_final), "median=", np.nanmedian(Q2_final), "mean=", np.nanmean(Q2_final))
        print("[DEBUG] #selected@", Qpoint2, "=", int(np.sum(Q2_final < Qpoint2)))


        # (선택) 바깥 반복별 결과 파일로 따로 저장
        out_path = get_result_path(f"stage2_final_selected_outer{outer}.tsv")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("global_index\tQ2\tPIP\n")
            for i, gidx in enumerate(selectid):
                q2  = Q2_final[i] if i < len(Q2_final) else np.nan
                pip = pips_final[i] if (pips_final is not None and i < len(pips_final)) else np.nan
                f.write(f"{gidx}\t{q2:.6f}\t{('NA' if isinstance(pip, float) and (np.isnan(pip)) else (f'{pip:.6f}' if isinstance(pip, (float, np.floating)) else 'NA'))}\n")

        # ★ 다음 바깥 반복의 전역 초깃값으로 사용
        global_warmstart = list(map(int, final_indices))

if __name__ == "__main__":
    main_hybrid()
