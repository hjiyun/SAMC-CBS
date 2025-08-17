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
        shrinkage_lambda=0.1,     # 상관행렬 수축 강도 λ: R = (1-λ)R0 + λI  (수치 안정성 향상)
        prior_inclusion_prob=0.5, # 초기 γ 샘플링 및 (옵션) 베르누이 사전에 쓰일 포함확률 π
        use_bernoulli_prior=False,# True면 조합적 사전에 더해 독립 Bernoulli(π) 항을 추가합니다.
        probabilistic_selection=False,  # <-- not used in exact version (현재 구현에서는 사용하지 않습니다)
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
    # Original Likelihood / Prior from user code  (do not change)
    # -------------------------------------------------------------
    def log_marginal_likelihood(self, gamma, H_gamma=None, nu=None, lamb=None):
        """
        ■ 목적:
          선택된 변수 집합 γ에 대한 로그 주변우도 log p(y | γ)를 계산합니다. (상수항 제외)
          베이지안 선형회귀 모델에서 β와 σ^2를 적분 소거한 결과를 사용합니다.

        ■ 하이퍼파라미터:
          - β_γ ~ N(0, H_γ)
          - σ^2 ~ IG(ν/2, νλ/2)
        """
        # 인자가 없으면 생성자에서 설정한 값을 사용합니다.
        H_gamma = self.H_gamma if H_gamma is None else H_gamma
        nu = self.nu if nu is None else nu
        lamb = self.lamb if lamb is None else lamb

        gamma = np.array(gamma, dtype=bool)  # γ를 불리언 마스크로 변환
        Xg = self.X[:, gamma]                # 선택된 변수만 추출 (n × p_γ)
        n = self.n
        p_gamma = Xg.shape[1]                # 포함 변수 수 p_γ

        # 스칼라 H_γ가 들어오면 p_γ × p_γ 대각행렬로 확장합니다.
        if np.isscalar(H_gamma):
            H_gamma = H_gamma * np.eye(p_gamma)

        # A = I_n + X_γ H_γ X_γ'  → 복잡도(모델 크기)에 대한 패널티 성분에 해당
        A = np.eye(n) + Xg @ H_gamma @ Xg.T
        log_det_A = np.linalg.slogdet(A)[1]  # 안정적인 로그행렬식 계산

        # K_γ = X_γ'X_γ + H_γ^{-1}
        H_inv = np.linalg.inv(H_gamma)
        K_gamma = Xg.T @ Xg + H_inv
        K_inv = np.linalg.inv(K_gamma)       # (참고) 더 안전하게는 Cholesky 기반 solve를 권장합니다.

        # Q_γ = νλ + y'(I - X_γ K_γ^{-1} X_γ')y  → 잔차 크기에 사전 스케일을 더한 항
        I_minus_proj = np.eye(n) - Xg @ K_inv @ Xg.T
        Q_gamma = nu * lamb + self.y.T @ I_minus_proj @ self.y
        log_Q = np.log(Q_gamma)

        # 최종: log p(y|γ) = -1/2 log|A| - (ν+n)/2 * log Q_γ  (상수항은 MH에서 상쇄되므로 생략)
        return -0.5 * log_det_A - ((nu + n) / 2.0) * log_Q

        # ※ 주의: p_γ=0(빈 모델)일 때는 H_γ가 0×0이 되어 inv에서 에러가 날 수 있습니다.
        #         실무에서는 p_γ==0일 때 A=I, Q=νλ + y'y로 단순화하여 별도 분기하는 것을 권장드립니다.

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

    def log_posterior_probability(self, gamma):
        """
        ■ 목적:
          로그 사후확률 log p(γ | y)를 계산합니다. (상수항 제외)
          = log p(y | γ) + log p(γ)
        """
        return self.log_marginal_likelihood(gamma) + self.log_prior_probability(gamma)


    # -------------------------------------------------------------
    # Algorithm 1  : Proposal (CBS / SSVS)
    # -------------------------------------------------------------
    def proposal_cbs_exact(self, gamma):
        """
        ■ 목적:
          add / del / swap 중 하나를 선택해 새로운 γ를 제안

        ■ move 선택 개요:
          - 가능한 move 집합을 만든 뒤(조건 충족 시), 그 중 '균등확률'로 하나를 고릅니다.
          - add: 포함집합 I에서 기준 변수를 하나 뽑아, 그와 '가장 덜 상관(|R| 최소)'인 제외변수를 추가
          - del: 포함집합 I에서 기준 변수를 하나 뽑아, 그와 '가장 상관(|R| 최대)'인 포함변수를 제거
          - swap: del 규칙으로 하나 제거한 뒤, 남은 포함집합에서 기준을 하나 뽑아
                  그와 '가장 덜 상관(|R| 최소)'인 제외변수를 추가
          - 동률이면 그 집합 내에서 균등 무작위 선택합니다.
        """
        gamma = gamma.copy()
        I = np.where(gamma == 1)[0]  # 현재 포함 변수 인덱스
        E = np.where(gamma == 0)[0]  # 현재 제외 변수 인덱스

        # 가능한 move 타입을 수집합니다.
        moves = []
        if len(E) > 0:
            moves.append("add")
        if len(I) > 0:
            moves.append("del")
        if (len(I) > 1) and (len(E) > 0):
            moves.append("swap")

        # 가능한 move가 없으면 현 상태 유지
        if not moves:
            return gamma

        # 가능한 것들 중 균등하게 한 가지 move를 고릅니다.
        mv = np.random.choice(moves)

        # ----- ADD -----
        if mv == "add":
            if len(I) == 0:
                # 포함 변수가 없으면 제외집합에서 임의로 하나 추가
                j = np.random.choice(E)
                gamma[j] = 1
                return gamma

            # 포함집합에서 기준 변수를 고르고, 그와 |상관|이 최소인 제외변수를 추가
            base = np.random.choice(I)
            corrs = np.abs(self.R[base, E])
            m = np.min(corrs)
            cand = E[corrs == m]     # 동률 후보들
            j = np.random.choice(cand)
            gamma[j] = 1
            return gamma

        # ----- DEL -----
        if mv == "del":
            if len(I) == 1:
                # 포함 변수가 1개면 그 변수를 제거
                gamma[I[0]] = 0
                return gamma
            # 포함집합에서 기준 변수를 고르고, 그와 |상관|이 최대인 포함변수를 제거
            base = np.random.choice(I)
            others = I[I != base]
            corrs = np.abs(self.R[base, others])
            M = np.max(corrs)
            cand = others[corrs == M]  # 동률 후보들
            j = np.random.choice(cand)
            gamma[j] = 0
            return gamma

        # ----- SWAP -----
        # 1) 포함집합에서 기준을 하나 뽑고, 그와 |상관|이 최대인 포함변수를 제거
        base = np.random.choice(I)
        others = I[I != base]
        corrs_del = np.abs(self.R[base, others])
        M = np.max(corrs_del)
        cand_del = others[corrs_del == M]
        j_del = np.random.choice(cand_del)
        gamma[j_del] = 0

        # 2) 제거 후 상태에서, 포함집합 중 기준을 하나 뽑아
        #    그와 |상관|이 최소인 제외변수를 추가
        I_after = np.where(gamma == 1)[0]
        E_after = np.where(gamma == 0)[0]

        if len(I_after) == 0:
            # 모두 제거되어 비었으면 제외집합에서 임의로 하나 추가
            j_add = np.random.choice(E_after)
            gamma[j_add] = 1
            return gamma

        base2 = np.random.choice(I_after)
        corrs_add = np.abs(self.R[base2, E_after])
        m2 = np.min(corrs_add)
        cand_add = E_after[corrs_add == m2]
        j_add = np.random.choice(cand_add)
        gamma[j_add] = 1
        return gamma


    def proposal_ssvs(self, gamma):
        """
        ■ 목적:
          단순 SSVS 스타일 제안: 임의의 좌표 하나를 0↔1 토글합니다.
        """
        gamma = gamma.copy()
        j = np.random.choice(self.p)
        gamma[j] = 1 - gamma[j]
        return gamma


    def hybrid_proposal(self, gamma):
        """
        ■ 목적:
          하이브리드 제안: 확률 φ로 CBS 제안, (1-φ)로 SSVS 제안을 사용합니다.
          - φ가 클수록 상관 기반 탐색을 더 자주 사용합니다.
        """
        if np.random.rand() < self.phi:
            return self.proposal_cbs_exact(gamma)
        return self.proposal_ssvs(gamma)


    # -------------------------------------------------------------
    # Metropolis–Hastings
    # -------------------------------------------------------------
    def metropolis_hastings_step(self, gamma):
        """
        ■ 목적:
          현재 상태 γ에서 제안 γ'를 만들고, MH 기준으로 수용/거부를 결정합니다.

        ■ 절차:
          1) prop = hybrid_proposal(γ)
          2) logp_cur = log p(γ | y), logp_new = log p(γ' | y)
          3) log α = logp_new - logp_cur
          4) U ~ Uniform(0,1).  log U < log α 이면 수용(γ←γ'), 아니면 거부(γ 유지)
        """
        self.n_proposals += 1
        prop = self.hybrid_proposal(gamma)
        logp_cur = self.log_posterior_probability(gamma)
        logp_new = self.log_posterior_probability(prop)

        log_alpha = logp_new - logp_cur
        if np.log(np.random.rand()) < log_alpha:
            self.n_accepted += 1
            return prop, True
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

