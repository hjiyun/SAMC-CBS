# 파일명: HybridCBS.py
import numpy as np
from scipy.special import gammaln

class HybridCBS:
    """
    ■ 목적:
      - 베이지안 변수선택(Bayesian variable selection)을 위해
        상관 기반 제안(CBS)과 단순 토글(SSVS)을 섞은(hybrid) MCMC를 수행합니다.
      - SAMC, SSVS, CBS 통합 하이브리드 알고리즘(main_hybrid.py) 내부에서 사용.
    """

    def __init__(
        self,
        X,
        y,
        correlation_matrix=None,
        phi=0.9,
        cbs_phi=0.5, 
        shrinkage_lambda=0.1,
        prior_inclusion_prob=0.5,
        use_bernoulli_prior=False,
        H_gamma=1.0,
        nu=1.0,
        lamb=1.0,
        random_state=None,
    ):
        self.X = np.array(X, dtype=float)
        self.y = np.array(y, dtype=float)
        self.n, self.p = self.X.shape
        self.phi = float(phi)
        self.cbs_phi = float(cbs_phi)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.prior_inclusion_prob = float(prior_inclusion_prob)
        self.use_bernoulli_prior = bool(use_bernoulli_prior)
        self.H_gamma = H_gamma
        self.nu = nu
        self.lamb = lamb

        if random_state is not None:
            np.random.seed(int(random_state))

        # 상관행렬 (shrinkage 반영)
        if correlation_matrix is None:
            R0 = np.corrcoef(self.X.T)
            R0 = np.nan_to_num(R0, nan=0.0)
            np.fill_diagonal(R0, 1.0)
        else:
            R0 = np.array(correlation_matrix, dtype=float)
            R0 = np.nan_to_num(R0, nan=0.0)
            np.fill_diagonal(R0, 1.0)

        self.R_original = R0
        self.R = (1.0 - self.shrinkage_lambda) * R0 + self.shrinkage_lambda * np.eye(self.p)

        # 사전 계산
        self.yty = float(np.dot(self.y, self.y))
        self.Xty = np.dot(self.X.T, self.y)
        self.n_proposals = 0
        self.n_accepted = 0


    # --------------------- 로그-가능도 ---------------------
    def log_marginal_likelihood(self, gamma, H_gamma=None, nu=None, lamb=None):
        H_gamma = self.H_gamma if H_gamma is None else H_gamma
        nu = self.nu if nu is None else nu
        lamb = self.lamb if lamb is None else lamb
        gamma = np.array(gamma, dtype=bool)
        Xg = self.X[:, gamma]
        n = self.n
        p_gamma = Xg.shape[1]

        if p_gamma == 0:
            Q_gamma = nu * lamb + self.yty
            return -((nu + n) / 2.0) * np.log(Q_gamma)

        if np.isscalar(H_gamma):
            H_gamma = H_gamma * np.eye(p_gamma)

        try:
            H_inv = np.linalg.inv(H_gamma)
            A = np.eye(n) + Xg @ H_gamma @ Xg.T
            log_det_A = np.linalg.slogdet(A)[1]
            K_gamma = Xg.T @ Xg + H_inv
            K_inv = np.linalg.inv(K_gamma)
            Q_gamma = nu * lamb + self.y.T @ (np.eye(n) - Xg @ K_inv @ Xg.T) @ self.y
            return -0.5 * log_det_A - ((nu + n) / 2.0) * np.log(Q_gamma)
        except np.linalg.LinAlgError:
            return -np.inf


    # --------------------- 로그-사전확률 ---------------------
    def log_prior_probability(self, gamma, use_bernoulli_prior=None, pi=None):
        use_bernoulli_prior = self.use_bernoulli_prior if use_bernoulli_prior is None else use_bernoulli_prior
        pi = self.prior_inclusion_prob if pi is None else pi
        gamma = np.array(gamma, dtype=int)
        p_gamma = int(np.sum(gamma))

        if p_gamma == 0:
            return np.log(1.0 / (self.p + 1.0))

        log_binom = (
            gammaln(self.p + 1)
            - gammaln(p_gamma + 1)
            - gammaln(self.p - p_gamma + 1)
        )
        log_prior = -log_binom - np.log(p_gamma)

        if use_bernoulli_prior and pi is not None and 0 < pi < 1:
            log_prior += p_gamma * np.log(pi) + (self.p - p_gamma) * np.log(1.0 - pi)
        return log_prior


    # --------------------- 로그-사후확률 ---------------------
    def log_posterior_probability(self, gamma):
        log_lik = self.log_marginal_likelihood(gamma)
        if np.isinf(log_lik):
            return -np.inf
        return log_lik + self.log_prior_probability(gamma)


    # --------------------- CBS 제안 ---------------------
    def proposal_cbs_exact(self, gamma):
        gamma = gamma.copy()
        I, E = np.where(gamma == 1)[0], np.where(gamma == 0)[0]
        p_cur = len(I)
        u = np.random.rand()
        if u < self.cbs_phi / 2.0:
            mv = "add"
        elif u < self.cbs_phi:
            mv = "del"
        else:
            mv = "swap"

        feasible = {
            "add": (p_cur > 0 and len(E) > 0),
            "del": (p_cur > 0),
            "swap": (p_cur > 1 and len(E) > 0),
        }
        if not feasible.get(mv, False):
            return gamma, {"noop": True, "move": mv}

        if mv == "add":
            base = np.random.choice(I)
            j = E[np.argmin(np.abs(self.R[base, E]))]
            gamma[j] = 1
        elif mv == "del":
            if p_cur == 1:
                j = I[0]
            else:
                base = np.random.choice(I)
                others = I[I != base]
                j = others[np.argmax(np.abs(self.R[base, others]))]
            gamma[j] = 0
        elif mv == "swap":
            base = np.random.choice(I)
            others = I[I != base]
            j_del = others[np.argmax(np.abs(self.R[base, others]))]
            gamma[j_del] = 0
            I_after, E_after = np.where(gamma == 1)[0], np.where(gamma == 0)[0]
            base2 = np.random.choice(I_after)
            j_add = E_after[np.argmin(np.abs(self.R[base2, E_after]))]
            gamma[j_add] = 1

        return gamma, {"noop": False, "move": mv}


    # --------------------- SSVS 제안 ---------------------
    def proposal_ssvs(self, gamma):
        gamma = gamma.copy()
        j = np.random.randint(self.p)
        gamma[j] = 1 - gamma[j]
        return gamma


    # --------------------- Hybrid Proposal ---------------------
    def hybrid_proposal(self, gamma):
        if np.random.rand() < self.phi:
            prop, info = self.proposal_cbs_exact(gamma)
            return prop, {"kernel": "CBS", **info}
        else:
            return self.proposal_ssvs(gamma), {"kernel": "SSVS", "noop": False, "move": None}


    # --------------------- Metropolis-Hastings ---------------------
    def metropolis_hastings_step(self, gamma, temperature: float = 1.0):
        self.n_proposals += 1
        prop, _ = self.hybrid_proposal(gamma)
        logp_cur = self.log_posterior_probability(gamma)
        logp_new = self.log_posterior_probability(prop)
        if np.isinf(logp_new):
            return gamma, False

        T = max(1.0, float(temperature))
        log_alpha = (logp_new - logp_cur) / T
        if np.log(np.random.rand()) < log_alpha:
            self.n_accepted += 1
            return prop, True
        return gamma, False


    # --------------------- MCMC 실행 ---------------------
    def run_mcmc(
        self,
        n_iterations,
        burn_in=1000,
        thin=1,
        T_start=2.0,
        T_end=1.0,
        init_gamma=None,
    ):
        """HybridCBS의 핵심 MCMC 실행 함수 (main_hybrid에서 호출)"""
        self.n_proposals = self.n_accepted = 0

        # 초기 상태
        if init_gamma is None:
            gamma = np.random.binomial(1, self.prior_inclusion_prob, self.p).astype(int)
        else:
            gamma = np.asarray(init_gamma, dtype=int).ravel()
            if gamma.size != self.p:
                raise ValueError(f"init_gamma length {gamma.size} != p {self.p}")
            gamma = (gamma != 0).astype(int)

        samples = []
        for it in range(n_iterations):
            t = T_start + (T_end - T_start) * (it / (n_iterations - 1)) if n_iterations > 1 else T_end
            gamma, _ = self.metropolis_hastings_step(gamma, temperature=t)
            if it >= burn_in and ((it - burn_in) % thin == 0):
                samples.append(gamma.copy())

        acc_rate = self.n_accepted / self.n_proposals if self.n_proposals > 0 else 0.0
        return {"samples": samples, "acceptance_rate": acc_rate}


    # --------------------- 포함 확률 계산 ---------------------
    def get_inclusion_probabilities(self, samples):
        if not samples:
            return np.zeros(self.p, dtype=float)
        return np.mean(np.asarray(samples, dtype=int), axis=0)
