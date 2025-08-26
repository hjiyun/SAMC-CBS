import numpy as np
from scipy.special import gammaln
import warnings   


class HybridCBS:
    """
    ■ 목적:
      - 베이지안 변수선택(Bayesian variable selection)을 위해
        상관 기반 제안(CBS)과 단순 토글(SSVS)을 섞은(hybrid) MCMC를 수행합니다.

    ■ 핵심 아이디어:
      - 상태는 변수 포함 벡터 γ ∈ {0,1}^p 입니다.
      - 제안은 (1) CBS: 상관행렬 R을 활용해 add/del/swap, (2) SSVS: 임의 좌표 토글을 섞어 생성합니다.
      - 수용/거부는 메트로폴리스–해스팅스 기준으로 결정합니다.
    """

    def __init__(
        self,
        X,
        y,
        correlation_matrix=None,   # (옵션) 외부에서 상관행렬을 직접 줄 수 있습니다.
        phi=0.9,                  # hybrid 비율: φ의 확률로 CBS, (1-φ)의 확률로 SSVS를 사용합니다.
        cbs_phi=0.5, 
        shrinkage_lambda=0.1,     # 상관행렬 수축 강도 λ: R = (1-λ)R0 + λI  (수치 안정성 향상)
        prior_inclusion_prob=0.5, # 초기 γ 샘플링 및 (옵션) 베르누이 사전에 쓰일 포함확률 π
        use_bernoulli_prior=False,# True면 조합적 사전에 더해 독립 Bernoulli(π) 항을 추가합니다.
        H_gamma=1.0,              # β_γ ~ N(0, H_γ) 사전의 공분산(스칼라면 I로 확장)
        nu=1.0,                   # σ^2 ~ IG(ν/2, νλ/2)의 shape 관련 하이퍼파라미터
        lamb=1.0,                 # σ^2 ~ IG(ν/2, νλ/2)의 scale 관련 하이퍼파라미터
        random_state=None,        # 재현 가능성을 위한 난수 시드
    ):

        # 입력 데이터 저장 (float 캐스팅)
        self.X = np.array(X, dtype=float)
        self.y = np.array(y, dtype=float)
        self.n, self.p = self.X.shape  # 표본 수 n, 변수 수 p
        self.phi = float(phi)
        self.cbs_phi = float(cbs_phi)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.prior_inclusion_prob = float(prior_inclusion_prob)
        self.use_bernoulli_prior = bool(use_bernoulli_prior)
        self.H_gamma = H_gamma
        self.nu = nu
        self.lamb = lamb

        # 난수 시드 고정 (재현성)
        if random_state is not None:
            np.random.seed(int(random_state))

        # ------------------------------------------------------------------
        # 상관행렬 R 계산(또는 주어진 correlation_matrix 사용) + 수축(shrinkage)
        # ------------------------------------------------------------------
        if correlation_matrix is None:
            # X의 열(변수) 간 상관행렬을 계산합니다.
            R0 = np.corrcoef(self.X.T)
            # NaN을 0으로 처리하고, 대각을 1.0으로 보정합니다.
            R0 = np.nan_to_num(R0, nan=0.0)
            np.fill_diagonal(R0, 1.0)
        else:
            R0 = np.array(correlation_matrix, dtype=float)
            R0 = np.nan_to_num(R0, nan=0.0)
            np.fill_diagonal(R0, 1.0)

        self.R_original = R0
        # 수축: R = (1-λ)R0 + λI  → 극단적 상관에 따른 수치 불안정 완화
        self.R = (1.0 - self.shrinkage_lambda) * R0 + \
                 self.shrinkage_lambda * np.eye(self.p)

        # (참고) 아래 두 값은 현재 코드에서는 직접 사용되지 않지만,
        #        확장 시(예: 효율적 계산) 유용할 수 있어 미리 계산해 둡니다.
        self.yty = float(np.dot(self.y, self.y))  # y'y
        self.Xty = np.dot(self.X.T, self.y)       # X'y

        # 제안/수락 카운터 (진단용)
        self.n_proposals = 0
        self.n_accepted = 0


    # -------------------------------------------------------------
    # Original Likelihood / Prior from user code
    # -------------------------------------------------------------
    
    # 선택된 변수집합 γ에 대해 β, σ²를 적분 소거한 로그 주변우도(상수 제외)를 계산
    def log_marginal_likelihood(self, gamma, H_gamma=None, nu=None, lamb=None):
        """
        ■ 목적:
          선택된 변수 집합 γ에 대한 로그 주변우도 log p(y | γ)를 계산합니다. (상수항 제외)
          베이지안 선형회귀 모델에서 β와 σ^2를 적분 소거한 결과를 사용합니다.

        ■ 하이퍼파라미터:
          - β_γ ~ N(0, H_γ)
          - σ^2 ~ IG(ν/2, νλ/2)
            """
        H_gamma = self.H_gamma if H_gamma is None else H_gamma
        nu = self.nu if nu is None else nu
        lamb = self.lamb if lamb is None else lamb
        gamma = np.array(gamma, dtype=bool)
        Xg = self.X[:, gamma]
        n = self.n
        p_gamma = Xg.shape[1]

        if p_gamma == 0:
            Q_gamma = nu * lamb + self.yty
            return - ((nu + n) / 2.0) * np.log(Q_gamma)  # log|A|=0

        if np.isscalar(H_gamma):
            H_gamma = H_gamma * np.eye(p_gamma)
        H_inv = np.linalg.inv(H_gamma)
        A = np.eye(n) + Xg @ H_gamma @ Xg.T
        log_det_A = np.linalg.slogdet(A)[1]
        K_gamma = Xg.T @ Xg + H_inv
        K_inv = np.linalg.inv(K_gamma)
        Q_gamma = nu * lamb + self.y.T @ (np.eye(n) - Xg @ K_inv @ Xg.T) @ self.y
        return -0.5 * log_det_A - ((nu + n) / 2.0) * np.log(Q_gamma)
    
    # 조합적 크기 패널티(+선택적 Bernoulli 사전)를 더한 모델 사전확률의 로그를 계산
    def log_prior_probability(self, gamma, use_bernoulli_prior=None, pi=None):
        """
        ■ 목적:
          γ에 대한 로그 사전확률 log p(γ)를 계산합니다.

        ■ 사전 구성(코드 구현):
          1) 조합적 사전 + 크기 패널티:
             - p_γ = 0  → log( 1 / (p+1) )        (빈 모델에 균등 질량)
             - 그 외    → -log C(p, p_γ) - log p_γ (복잡도 억제)
          2) (옵션) 독립 Bernoulli(π) 항 추가:
             + p_γ log π + (p - p_γ) log(1 - π)
        """
        # 인자가 생략되면 객체의 설정을 따릅니다.
        use_bernoulli_prior = self.use_bernoulli_prior if use_bernoulli_prior is None else use_bernoulli_prior
        pi = self.prior_inclusion_prob if pi is None else pi

        gamma = np.array(gamma, dtype=int)
        p_gamma = int(np.sum(gamma))  # 포함 변수 수

        if p_gamma == 0:
            # 빈 모델에 대한 로그 사전확률
            return np.log(1.0 / (self.p + 1.0))

        # -log C(p, p_γ)  (gammaln을 이용해 안정적으로 계산)
        log_binom = (
            gammaln(self.p + 1.0)
            - gammaln(p_gamma + 1.0)
            - gammaln(self.p - p_gamma + 1.0)
        )
        # -log p_γ  (같은 크기 모델이라도 크기가 커질수록 추가 패널티)
        log_prior = -log_binom - np.log(p_gamma)

        if use_bernoulli_prior and pi is not None:
            # 독립 Bernoulli(π) 항 추가
            # (참고) pi가 0 또는 1에 너무 가깝다면 log(0) 문제가 생길 수 있으니 주의가 필요합니다.
            log_prior += p_gamma * np.log(pi) + (self.p - p_gamma) * np.log(1.0 - pi)

        return log_prior

    # 로그 사후확률을 반환
    def log_posterior_probability(self, gamma):
        """
        ■ 목적:
          로그 사후확률 log p(γ | y)를 계산합니다. (상수항 제외)
          = log p(y | γ) + log p(γ)
        """
        return self.log_marginal_likelihood(gamma) + self.log_prior_probability(gamma)

# -------------------------------------------------------------------------------

    # 논문 식(6) 비율에 따라 add/del/swap을 무작위로 고르고 
    # 상관행렬 규칙에 따라 변수 인덱스를 선택해 CBS 제안 상태를 생성
    def proposal_cbs_exact(self, gamma):
        """
        ■ 목적: 논문 식 (6) 규칙에 맞춰 CBS 제안을 생성합니다.
        - move를 확률적으로 선택: add : del : swap = cbs_phi/2 : cbs_phi/2 : (1-cbs_phi)
        - 해당 move가 '가능'할 때만 수행합니다.
        - 불가능하면 이번 CBS 제안은 성립하지 않으므로 원상태와 함께 no-op을 반환합니다.
        반환:
        - 제안된 gamma (또는 원상태)
        - info 딕셔너리: {'noop': True/False, 'move': 'add'|'del'|'swap'|None}
        """
        gamma = gamma.copy()
        I = np.where(gamma == 1)[0]  # 현재 포함 변수 인덱스
        E = np.where(gamma == 0)[0]  # 현재 제외 변수 인덱스
        p_cur = len(I)

        # --- move 확률을 식 (6)에 맞춰 샘플 ---
        u = np.random.rand()    # 무작위 난수 u 로 move 타입을 선택
        
        # 난수 u를 구간으로 나누어 add/del/swap 중 하나를 확률적으로 선택
        if u < self.cbs_phi / 2.0:
            mv = "add"
        elif u < self.cbs_phi:
            mv = "del"
        else:
            mv = "swap"

        # --- 가능 조건(Feasibility) 정의 ---
        # add  : p_cur > 0 and len(E) > 0 (기준변수로 삼을 포함변수가 있어야 하고( p_cur>0 ), 추가할 제외변수도 있어야 함)
        # del  : p_cur > 0 (최소 1개는 포함돼 있어야 함( p_cur>0)
        # swap : p_cur > 1 and len(E) > 0 (제거할 포함변수(최소 2개)와 추가할 제외변수가 필요)
        feasible = {
            "add":  (p_cur > 0) and (len(E) > 0),
            "del":  (p_cur > 0),
            "swap": (p_cur > 1) and (len(E) > 0),
        }

        if not feasible[mv]:
            # 이번 CBS 시도는 제안 자체가 성립하지 않음 → no-op
            # oop=True는 나중에 MH 단계에서 q_fwd=0 → 즉시 거절
            return gamma, {"noop": True, "move": mv}

        # ---- 각 move를 식 (6) 텍스트 설명대로 수행 ----
        if mv == "add":
            # 1) 포함집합 I에서 기준 변수 base를 균등(확률 1/p_cur)으로 선택
            base = np.random.choice(I)
            # 2) E 중 |rho_{i'j}|(|상관|이 가장 작은 변수)가 최소인 j를 선택 (동률이면 균등으로 랜덤 선택)
            corrs = np.abs(self.R[base, E])
            m = np.min(corrs)
            cand = E[corrs == m]
            # 선택된 j를 포함으로 바꾸어(gamma[j]=1) 새 상태를 반환
            j = np.random.choice(cand)
            gamma[j] = 1
            return gamma, {"noop": False, "move": "add"}

        if mv == "del":
            # p_cur == 1이면 others가 비어 max()에서 에러 → 특수 처리
            if p_cur == 1:
                gamma[I[0]] = 0
                return gamma, {"noop": False, "move": "del"}

            # 1) I에서 기준 i' ~ Uniform(I)
            base = np.random.choice(I)
            # 2) I\{i'} 중 |rho_{i'j}|가 최대인 j를 제거 (동률이면 균등)
            others = I[I != base]
            # others는 p_cur > 1에서만 비지 않음 (위 특수 처리로 안전)
            corrs = np.abs(self.R[base, others])
            M = np.max(corrs)
            cand = others[corrs == M]
            j = np.random.choice(cand)
            gamma[j] = 0
            return gamma, {"noop": False, "move": "del"}

        # swap
        # 1) I에서 기준 i' ~ Uniform(I)
        base = np.random.choice(I)
        # 2) I\{i'} 중 |rho_{i'j_del}| 최대인 j_del 제거
        others = I[I != base]
        corrs_del = np.abs(self.R[base, others])
        M = np.max(corrs_del)
        cand_del = others[corrs_del == M]
        j_del = np.random.choice(cand_del)
        gamma[j_del] = 0

        # 3) (제거 후) I_after에서 기준 base2 ~ Uniform(I_after)
        I_after = np.where(gamma == 1)[0]
        E_after = np.where(gamma == 0)[0]
        # (swap의 가능 조건에서 I_after 최소 1, E_after 최소 1이 보장됨)
        base2 = np.random.choice(I_after)
        # 4) E_after 중 |rho_{base2, j_add}| 최소인 j_add 추가
        corrs_add = np.abs(self.R[base2, E_after])
        m2 = np.min(corrs_add)
        cand_add = E_after[corrs_add == m2]
        j_add = np.random.choice(cand_add)
        gamma[j_add] = 1
        return gamma, {"noop": False, "move": "swap"}

    # 임의의 좌표 하나를 0↔1 토글하여 SSVS 제안 상태를 생성
    def proposal_ssvs(self, gamma):
        gamma = gamma.copy()
        j = np.random.choice(self.p)
        gamma[j] = 1 - gamma[j]
        return gamma

    # 확률 φ로 CBS, 1−φ로 SSVS를 선택해 혼합 제안 상태와 부가정보(info)를 반환
    def hybrid_proposal(self, gamma):
        if np.random.rand() < self.phi:
            prop, info = self.proposal_cbs_exact(gamma)
            return prop, {'kernel': 'CBS', **info}
        else:
            return self.proposal_ssvs(gamma), {'kernel': 'SSVS', 'noop': False, 'move': None}

    #  식(6)에 따라 add/del/swap 전이 방향별 CBS 전이확률 qCBS​(γ′∣γ) 계산
    def _q_cbs(self, p_cur, p_new, cbs_phi):
        I_size = p_cur
        E_size = self.p - p_cur 
        if p_cur == 0:
            return 0.0
        # add
        if p_new == p_cur + 1:
            add_ok = (I_size > 0) and (E_size < self.p)  # E 비어있으면 불가
            return (cbs_phi / (2.0 * p_cur)) if add_ok else 0.0
        # del
        if p_new == p_cur - 1:
            del_ok = (I_size > 0)
            return (cbs_phi / (2.0 * p_cur)) if del_ok else 0.0
        # swap
        if p_new == p_cur:
            swap_ok = (I_size > 1) and (E_size < self.p)
            return ((1.0 - cbs_phi) / p_cur) if swap_ok else 0.0
        return 0.0

    # SSVS 전이확률 q 계산 (좌표 한 개 토글)
    # ∣pγ′​−pγ​∣=1 에서만 균등 1/p, 그 외는 0
    def _q_ssvs(self, p_cur, p_new):
        d = abs(p_cur - p_new)
        return (1.0 / self.p) if d == 1 else 0.0


    # -------------------------------------------------------------
    # Metropolis–Hastings
    # -------------------------------------------------------------
    def metropolis_hastings_step(self, gamma):
        self.n_proposals += 1
        prop, info = self.hybrid_proposal(gamma)
        #확률 phi로 CBS, 1-phi로 SSVS.
        #info에는 어떤 커널/무브가 선택되었는지, no-op 여부

        # 사후 로그
        logp_cur = self.log_posterior_probability(gamma)    # 현재 상태: π(γ)
        logp_new = self.log_posterior_probability(prop)     # 제안 상태: π(γ′)

        # 혼합 제안분포 q_total(·)
        # 현재/제안 모델의 크기(선택 변수 개수)
        p_cur = int(np.sum(gamma))
        p_new = int(np.sum(prop))

        ## CBS 전방/역방향 전이확률을 계산
        # p_new == p_cur + 1이면 add, p_new == p_cur - 1이면 del, p_new == p_cur이면 swap.
        # 분자 계수는 식(6): add/del은 cbs_phi/2, swap은 1-cbs_phi.
        q_cbs_fwd  = self._q_cbs(p_cur, p_new, self.cbs_phi)
        q_cbs_rev  = self._q_cbs(p_new, p_cur, self.cbs_phi)
        # SSVS 전이확률(좌표 하나 토글): |p_cur-p_new|==1이면 1/p, 아니면 0
        q_ssvs_fwd = self._q_ssvs(p_cur, p_new)
        q_ssvs_rev = self._q_ssvs(p_new, p_cur)

        #혼합 제안분포 
        # 𝑞_mix = 𝜙 𝑞_CBS+(1−𝜙) 𝑞_SSVS 의 전방/역방향 전체 확률을 만듭니다.
        q_fwd = self.phi * q_cbs_fwd + (1.0 - self.phi) * q_ssvs_fwd
        q_rev = self.phi * q_cbs_rev + (1.0 - self.phi) * q_ssvs_rev

        # 제안 불능(확률 0) 방지
        if q_fwd == 0.0:
            return gamma, False

        # MH 수용비(로그)
        log_alpha = (logp_new - logp_cur) + (np.log(q_rev) - np.log(q_fwd))

        # U∼Unif(0,1)에 대해 logU < logα이면 수용, 아니면 거절.
        if np.log(np.random.rand()) < log_alpha:
            self.n_accepted += 1
            return prop, True
        else:
            return gamma, False


    # -------------------------------------------------------------
    # MCMC
    # -------------------------------------------------------------
    def run_mcmc(self, n_iterations, burn_in=1000, thin=1):
        """
        ■ 목적:
          MCMC를 n_iterations 번 수행하면서 샘플을 수집합니다.  

        ■ 설정:
          - 초기 γ0 ~ Bernoulli(π) 독립 샘플링
          - burn-in 이후부터 thin 간격으로 샘플을 저장
          - 수락률(accepted/proposed) 등 요약을 반환
        """
        
        # 초기 상태: 각 좌표를 확률 prior_inclusion_prob로 포함(1)시킵니다.
        gamma = np.random.binomial(1, self.prior_inclusion_prob, self.p).astype(int)

        samples = []
        for it in range(n_iterations):
            gamma, _ = self.metropolis_hastings_step(gamma)
            # burn-in 지나고 thin 간격에 맞는 시점만 저장
            if it >= burn_in and ((it - burn_in) % thin == 0):
                samples.append(gamma.copy())

        # 수락률 계산 (0으로 나누기 방지)
        acc_rate = self.n_accepted / self.n_proposals if self.n_proposals > 0 else 0.0
    
        return {
            "samples": samples,                 # 저장된 γ 샘플 목록 (list of arrays)
            "acceptance_rate": acc_rate,        # 수락률
            "n_proposals": self.n_proposals,    # 제안 수
            "n_accepted": self.n_accepted,      # 수락 수
        }

    def get_inclusion_probabilities(self, samples):
        """
        ■ 목적:
          수집된 γ 샘플들로부터 변수별 사후 포함확률(PIP) = P(γ_j=1 | y)을 추정합니다.
          방법: 각 좌표의 평균을 계산합니다.
        """
        if not samples:
            return np.zeros(self.p, dtype=float)
        S = np.asarray(samples, dtype=int)  # (num_samples × p) 배열
        return np.mean(S, axis=0)          # 열(변수)별 평균 → 포함확률 벡터

'''
# ----------------------------------------------------------------------
# 합성 데이터 생성 함수 (간단 예시)
# ----------------------------------------------------------------------
def generate_synthetic_data(n=30, p=4, correlation=0.3, sigma=1.0, seed=0):
        """
        ■ 목적:
          상관구조(Toeplitz)와 희소 β를 가진 합성 데이터를 생성합니다.
          - cov[i,j] = correlation^|i-j|
          - β의 앞 2개만 비제로(예시) → 변수선택의 ground truth 역할
        """
        rng = np.random.default_rng(seed)
        # Toeplitz covariance
        idx = np.arange(p)
        cov = correlation ** np.abs(idx[:, None] - idx[None, :])
        X = rng.multivariate_normal(mean=np.zeros(p), cov=cov, size=n)
        # sparse beta
        beta = np.zeros(p)
        beta[:2] = [2.0, -1.5]   # 앞 두 개만 nonzero로 예시
        y = X @ beta + rng.normal(0, sigma, size=n)
        return X, y, beta


# ----------------------------------------------------------------------

if __name__ == "__main__":
    # 1. 데이터 생성 (합성)
    X, y, true_beta = generate_synthetic_data(n=30, p=4, correlation=0.3)

    # 2. 객체 생성 (하이퍼파라미터는 필요에 따라 조정하십시오)
    cbs = HybridCBS(
        X, y,
        phi=0.9,                 # CBS 제안 사용 비율(높을수록 상관 기반 탐색 비중 ↑)
        cbs_phi=0.5,
        shrinkage_lambda=0.2,     # 상관행렬 수축 강도(수치 안정성 ↑, 상관정보는 다소 완화)
        use_bernoulli_prior=True, # 조합 사전에 Bernoulli(π) 항 추가
        prior_inclusion_prob=0.15,# 초기 γ 및 Bernoulli 사전에서의 포함확률 π
        H_gamma=1.0,              # β_γ 사전 공분산(스칼라→I로 확장)
        nu=1.0,                   # IG 사전 하이퍼파라미터
        lamb=1.0,                 # IG 사전 하이퍼파라미터
        random_state=42
    )

    # 3. MCMC 실행
    res = cbs.run_mcmc(n_iterations=2000, burn_in=300, thin=2)

    # 4. 결과 출력
    print("Acceptance rate:", res["acceptance_rate"])  # 체인 이동성 진단(너무 낮으면 제안/파라미터 조정 고려)
    incl = cbs.get_inclusion_probabilities(res["samples"])
    print("Inclusion probs:", incl)                    # 변수별 사후 포함확률(PIP)
'''
# ===== 1번 =====
import os

if __name__ == "__main__":

    # 1) 경로 설정
    base_dir = r"C:/Users/user/Desktop/sam"
    path_X = os.path.join(base_dir, "X.txt")
    path_y = os.path.join(base_dir, "Y.txt")
    path_R = os.path.join(base_dir, "gamma_X.txt")       # 있다면 사용(선택)
    path_beta = os.path.join(base_dir, "beta_true.txt")  # 있다면 평가(선택)

    # 2) 데이터 로드
    X = np.loadtxt(path_X)
    y = np.loadtxt(path_y).ravel()

    n, p = X.shape
    print(f"Loaded: X={X.shape}, y={y.shape}")

    # 3) 상관행렬 로드
    if os.path.exists(path_R):
        R = np.loadtxt(path_R)
    else:
        R = None


    # 4) HybridCBS 초기화
    cbs = HybridCBS(
        X, y,
        correlation_matrix=R,     # R가 None이면 내부에서 corrcoef(X.T) 사용
        phi=0.9,
        cbs_phi=0.5,
        shrinkage_lambda=0.2,     # 0.1~0.3 권장
        use_bernoulli_prior=True,
        prior_inclusion_prob=10/max(1, p),  # 관련변수 10개 가정 시
        H_gamma=1.0,
        nu=1.0,
        lamb=1.0,
    )

    # 5) MCMC 실행
    res = cbs.run_mcmc(n_iterations=4000, burn_in=1000, thin=5)
    pip = cbs.get_inclusion_probabilities(res["samples"])
    print(f"Acceptance rate: {res['acceptance_rate']:.3f}")

    # 6) 결과 요약(선택)
    k = 10  # “10개로”라고 하셨으므로 상위 10개를 기본으로 보고
    if os.path.exists(path_beta):
        beta_true = np.loadtxt(path_beta).ravel()
        true_support = np.where(beta_true != 0)[0]
        k = len(true_support) if len(true_support) > 0 else k
        print(f"True nonzeros (k={len(true_support)}): {sorted(map(int, true_support))}")
    else:
        true_support = None

    topk = np.argsort(pip)[::-1][:k]
    print(f"Top-{k} indices by PIP: {list(map(int, topk))}")
    print(f"PIP(top-{k}): {[round(float(pip[j]),3) for j in topk]}")

    if true_support is not None and len(true_support) > 0:
        hit = np.intersect1d(topk, true_support).size
        hit_rate = hit / len(true_support)
        print(f"hit-rate@k = {hit_rate:.3f}")
     # true support 정의
    true_support = np.array([1,10,20,30,40,50,60,70,80,90])
    k = len(true_support)

    # Top-k by PIP
    topk = np.argsort(pip)[::-1][:k]

    # hit-rate 계산
    hit = np.intersect1d(topk, true_support).size
    hit_rate = hit / k   


#======== 10번 ========
if __name__ == "__main__":

    # 1) 경로 설정
    base_dir = r"C:/Users/user/Desktop/sam"
    path_X = os.path.join(base_dir, "X.txt")
    path_y = os.path.join(base_dir, "Y.txt")
    path_R = os.path.join(base_dir, "gamma_X.txt")
    path_beta = os.path.join(base_dir, "beta_true.txt")

    # 2) 데이터 로드
    X = np.loadtxt(path_X)
    y = np.loadtxt(path_y).ravel()
    n, p = X.shape

    # 3) 상관행렬 로드
    R = np.loadtxt(path_R) if os.path.exists(path_R) else None

    # 4) 정답 집합(루프 밖에서 한 번만 결정)
    if os.path.exists(path_beta):
        beta_true = np.loadtxt(path_beta).ravel()
        true_support = np.where(beta_true != 0)[0]
    else:
        # 파일이 없으면, 사용자 지정 정답 집합 사용
        true_support = np.array([1,10,20,30,40,50,60,70,80,90])
    k = len(true_support)

    # ===== 10회 반복 =====
    for run in range(1, 11):
        # 5) HybridCBS 초기화 (매번 새 체인 시작)
        cbs = HybridCBS(
            X, y,
            correlation_matrix=R,   # None이면 내부에서 corrcoef(X.T) 사용
            phi=0.9,
            cbs_phi=0.5,
            shrinkage_lambda=0.2,
            use_bernoulli_prior=True,
            prior_inclusion_prob=10/max(1, p),
            H_gamma=1.0,
            nu=1.0,
            lamb=1.0,
        )

        # 6) MCMC 실행
        res = cbs.run_mcmc(n_iterations=10000, burn_in=1000, thin=5)
        pip = cbs.get_inclusion_probabilities(res["samples"])

        # 7) 결과 출력
        print(f"\n=== Run {run} ===")
        print(f"Acceptance rate: {res['acceptance_rate']:.3f}")

        topk = np.argsort(pip)[::-1][:k]
        print(f"True nonzeros (k={k}): {sorted(map(int, true_support))}")
        print(f"Top-{k} indices by PIP: {list(map(int, topk))}")
        print(f"PIP(top-{k}): {[round(float(pip[j]),3) for j in topk]}")

        # hit-rate@k 계산 (정답 집합은 루프 밖에서 고정)
        hit = np.intersect1d(topk, true_support).size
        hit_rate = hit / k
        print(f"hit-rate@{k} = {hit_rate:.3f}")

    
