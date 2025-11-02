# 파일명: HybridCBS.py

import numpy as np
from scipy.special import gammaln

def _ss_shrink_cov_to_corr(X):
    """Schäfer–Strimmer(2005) shrinkage correlation matrix"""
    X = np.asarray(X, float)
    n, p = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    S = (Xc.T @ Xc) / (n - 1)
    F = np.diag(np.diag(S))

    pi_hat = 0.0
    for t in range(n):
        xt = Xc[t][:, None]
        St = xt @ xt.T
        diff = St - S
        pi_hat += np.sum(diff * diff)
    pi_hat /= n

    gamma_hat = np.sum((S - F) ** 2)
    lam = 0.0 if gamma_hat <= 1e-15 else max(0.0, min(1.0, pi_hat / gamma_hat))

    S_shrink = (1.0 - lam) * S + lam * F
    d = np.sqrt(np.clip(np.diag(S_shrink), 1e-12, None))
    corr = S_shrink / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr, float(lam)


class HybridCBS:
    """
    ■ 목적:
      - 베이지안 변수선택(Bayesian variable selection)을 위해
        상관 기반 제안(CBS)과 단순 토글(SSVS)을 섞은(hybrid) MCMC를 수행합니다.
    """
    def __init__(
        self,
        X,
        y,
        correlation_matrix=None,
        phi=0.9,
        cbs_phi=0.5, 
        shrinkage_lambda=0.1,
        prior_inclusion_prob=0.05,
        use_bernoulli_prior=False,
        H_gamma=1.0,
        nu=1.0,
        lamb=1.0,
        random_state=None,
    ):
        """
        HybridCBS 초기화:
        - X, y를 중앙화/표준화하여 절편 없는 사후식에 맞춤
        - Schäfer–Strimmer shrinkage correlation 사용 가능
        - XᵀX 캐싱으로 속도 개선
        """

        # --- 표준화: 절편 없는 사후식에 필수적(중앙화), 권장(스케일 정규화) ---
        X = np.asarray(X, float)
        y = np.asarray(y, float)

        # 열별 평균/표준편차
        X_mean = X.mean(axis=0, keepdims=True)
        X_std = X.std(axis=0, keepdims=True)
        X_std[X_std < 1e-12] = 1.0  # 상수열 방지

        y_mean = y.mean()
        y_std = y.std()
        if y_std < 1e-12:
            y_std = 1.0

        # 중앙화 + 표준화
        Xz = (X - X_mean) / X_std
        yz = (y - y_mean) / y_std

        # 내부 계산용 데이터
        self.X = Xz
        self.y = yz
        self.n, self.p = self.X.shape

        # --- 기본 설정 ---
        self.phi = float(phi)
        self.cbs_phi = float(cbs_phi)
        self.shrinkage_lambda = None if shrinkage_lambda is None else float(shrinkage_lambda)
        self.prior_inclusion_prob = float(prior_inclusion_prob)
        self.use_bernoulli_prior = bool(use_bernoulli_prior)
        self.H_gamma = H_gamma
        self.nu = nu
        self.lamb = lamb
        self.max_vars = 100  # 최대 변수 개수 제한

        if random_state is not None:
            np.random.seed(int(random_state))

        # --- 상관행렬 계산 ---
        if correlation_matrix is None:
            if shrinkage_lambda is None:
                R0, lam_hat = _ss_shrink_cov_to_corr(self.X)
                self.shrinkage_lambda = lam_hat
            else:
                R_raw = np.corrcoef(self.X.T)
                R_raw = np.nan_to_num(R_raw, nan=0.0)
                np.fill_diagonal(R_raw, 1.0)
                R0 = (1.0 - shrinkage_lambda) * R_raw + shrinkage_lambda * np.eye(self.p)
        else:
            R0 = np.array(correlation_matrix, dtype=float)
            R0 = np.nan_to_num(R0, nan=0.0)
            np.fill_diagonal(R0, 1.0)

        self.R_original = R0
        self.R = R0

        # --- 사전 계산값 ---
        self.G = self.X.T @ self.X   # XᵀX 캐싱
        self.yty = float(np.dot(self.y, self.y))
        self.Xty = np.dot(self.X.T, self.y)

        self.n_proposals = 0
        self.n_accepted = 0


    def log_marginal_likelihood(self, gamma, H_gamma=None, nu=None, lamb=None):
        H_gamma = self.H_gamma if H_gamma is None else H_gamma
        nu = self.nu if nu is None else nu
        lamb = self.lamb if lamb is None else lamb
        gamma = np.array(gamma, dtype=bool)
        idx = np.where(gamma)[0]
        n = self.n
        p_gamma = len(idx)

        # 사전 계산된 XᵀX 사용 (self.G)
        if p_gamma == 0:
            Q_gamma = nu * lamb + self.yty
            return -((nu + n) / 2.0) * np.log(Q_gamma)

        if np.isscalar(H_gamma):
            H_gamma = H_gamma * np.eye(p_gamma)

        try:
            H_inv = np.linalg.inv(H_gamma)
            # XᵀX 부분행렬만 추출
            XgTXg = self.G[np.ix_(idx, idx)]

            # K = XᵀX + H⁻¹
            K_gamma = XgTXg + H_inv
            signK, logdetK = np.linalg.slogdet(K_gamma)
            if signK <= 0:
                return -np.inf

            # 로그결정식 보조정리: |I + X H Xᵀ| = |K|·|H|
            signH, logdetH = np.linalg.slogdet(H_gamma)
            if signH <= 0:
                return -np.inf
            log_det_A = logdetK + logdetH

            # 잔차제곱합 Q = νλ + yᵀ(I - Xg K⁻¹ Xgᵀ) y
            Xg = self.X[:, idx]
            K_inv = np.linalg.inv(K_gamma)
            resid = self.y - Xg @ (K_inv @ (Xg.T @ self.y))
            Q_gamma = nu * lamb + float(resid.T @ resid)

            return -0.5 * log_det_A - ((nu + n) / 2.0) * np.log(Q_gamma)
        except np.linalg.LinAlgError:
            return -np.inf


    def log_prior_probability(self, gamma, use_bernoulli_prior=None, pi=None):
        use_bernoulli_prior = self.use_bernoulli_prior if use_bernoulli_prior is None else use_bernoulli_prior
        pi = self.prior_inclusion_prob if pi is None else pi
        gamma = np.array(gamma, dtype=int)
        p_gamma = int(np.sum(gamma))
        p = self.p

        if use_bernoulli_prior:
            # 독립 베르누이 사전: Π_j Bern(pi)  (논문/실무에서 p가 큰 경우 일반적)
            # p_gamma=0일 때도 자동으로 확률이 (1-pi)^p 로 들어갑니다.
            if 0.0 < pi < 1.0:
                return p_gamma * np.log(pi) + (p - p_gamma) * np.log(1.0 - pi)
            else:
                return -np.inf  # pi가 0 또는 1이면 비정상
        else:
            # 조합형(모델 크기 균등 등): 원 코드를 유지하고 싶다면 이 케이스에서만 사용
            from scipy.special import gammaln
            if p_gamma == 0:
                return np.log(1.0 / (p + 1.0))
            log_binom = (gammaln(p + 1) - gammaln(p_gamma + 1) - gammaln(p - p_gamma + 1))
            log_prior = -log_binom - np.log(p_gamma)
            return log_prior


    def log_posterior_probability(self, gamma):
        log_lik = self.log_marginal_likelihood(gamma)
        if np.isinf(log_lik):
            return -np.inf
        return log_lik + self.log_prior_probability(gamma)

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

        # 각 move의 가능 여부
        feasible = {
            "add": (len(E) > 0 and (p_cur > 0 or len(E) > 0)),  # p_cur==0도 허용
            "del": (p_cur > 0),
            "swap": (p_cur > 0 and len(E) > 0)
        }
        if not feasible[mv]:
            return gamma, {"noop": True, "move": mv}

        if mv == "add":
            # 항상 y와의 상관이 큰 변수를 우선적으로 추가
            if not hasattr(self, "xy"):
                self.xy = self.X.T @ self.y
            # 아직 선택되지 않은 변수 중 y와 상관이 큰 후보
            j_add = E[np.argmax(np.abs(self.xy[E]))]
            gamma[j_add] = 1
            return gamma, {"noop": False, "move": mv, "add": j_add}


        elif mv == "del":
            if p_cur == 1:
                j_del = I[0]
            else:
                base = np.random.choice(I)
                others = I[I != base]
                # 베이스와 가장 |R| 큰 것을 제거(중복/공선성 완화 목적이라면 합리적)
                j_del = others[np.argmax(np.abs(self.R[base, others]))]
            gamma[j_del] = 0
            return gamma, {"noop": False, "move": mv, "base": base if p_cur>1 else I[0], "del": j_del}

        else:  # swap
            base = np.random.choice(I)
            others = I[I != base] if p_cur > 1 else I
            j_del = others[np.argmax(np.abs(self.R[base, others]))]
            gamma[j_del] = 0
            I_after, E_after = np.where(gamma == 1)[0], np.where(gamma == 0)[0]
            base2 = np.random.choice(I_after) if len(I_after) > 0 else base
            j_add = E_after[np.argmin(np.abs(self.R[base2, E_after]))]
            gamma[j_add] = 1
            return gamma, {"noop": False, "move": mv, "base": base, "del": j_del, "base2": base2, "add": j_add}

    def proposal_ssvs(self, gamma):
        gamma = gamma.copy()
        j = np.random.randint(self.p)
        gamma[j] = 1 - gamma[j]
        return gamma

    def hybrid_proposal(self, gamma):
        if np.random.rand() < self.phi:
            prop, info = self.proposal_cbs_exact(gamma)
            return prop, {'kernel': 'CBS', **info}
        else:
            return self.proposal_ssvs(gamma), {'kernel': 'SSVS', 'noop': False, 'move': None}

    def _q_cbs(self, p_cur, p_new, cbs_phi):
        if p_cur == 0:
            return (cbs_phi / 2.0) if (p_new == 1) else 0.0

        delta = p_new - p_cur
        if abs(delta) == 1:
            return (cbs_phi / 2.0) / p_cur
        elif delta == 0:
            return (1.0 - cbs_phi) / p_cur
        else:
            return 0.0

    def _q_ssvs(self, p_cur, p_new):
        return (1.0 / self.p) if abs(p_cur - p_new) == 1 else 0.0

    def metropolis_hastings_step(self, gamma, temperature: float = 1.0):
        self.n_proposals += 1
        prop, _ = self.hybrid_proposal(gamma)

        p_cur  = int(np.sum(gamma))
        p_prop = int(np.sum(prop))

        # --- 핵심 수정: 상한 로직 ---
        if p_cur > self.max_vars:
            if p_prop >= p_cur:  
                return gamma, False
        else:
            if p_prop > self.max_vars:
                return gamma, False

        # 이하 기존 MH 계산
        logp_cur = self.log_posterior_probability(gamma)
        logp_new = self.log_posterior_probability(prop)
        if np.isinf(logp_new):
            return gamma, False

        q_cbs_fwd = self._q_cbs(p_cur, p_prop, self.cbs_phi)
        q_cbs_rev = self._q_cbs(p_prop, p_cur, self.cbs_phi)
        q_ssvs_fwd = self._q_ssvs(p_cur, p_prop)
        q_ssvs_rev = self._q_ssvs(p_prop, p_cur)

        q_fwd = self.phi * q_cbs_fwd + (1.0 - self.phi) * q_ssvs_fwd
        q_rev = self.phi * q_cbs_rev + (1.0 - self.phi) * q_ssvs_rev
        if q_fwd <= 0.0 or q_rev <= 0.0:
            return gamma, False

        T = max(1.0, float(temperature))
        log_alpha = ((logp_new - logp_cur) / T) + (np.log(q_rev) - np.log(q_fwd))
        if np.log(np.random.rand()) < log_alpha:
            self.n_accepted += 1
            return prop, True
        return gamma, False


    
    def run_mcmc(
        self,
        n_iterations,
        burn_in=1000,
        thin=1,
        T_start: float = 8.0, T_end: float = 1.0, cool_steps: int = 100_000,
        init_gamma=None,
        verbose=True, ):
        self.n_proposals = 0
        self.n_accepted = 0

        # ----- 초기 상태 설정 -----
        if init_gamma is None:
            gamma = np.random.binomial(1, self.prior_inclusion_prob, self.p).astype(int)
            k = int(np.sum(gamma))
            if k > self.max_vars:
                ones_idx = np.where(gamma == 1)[0]
                drop = np.random.choice(ones_idx, size=(k - self.max_vars), replace=False)
                gamma[drop] = 0
        else:
            gamma = np.array(init_gamma, dtype=int).copy()
            k = int(np.sum(gamma))
            if k > self.max_vars:
                ones_idx = np.where(gamma == 1)[0]
                drop = np.random.choice(ones_idx, size=(k - self.max_vars), replace=False)
                gamma[drop] = 0

        samples = []

        # ----- MCMC 루프 -----
        for it in range(n_iterations):
            # 현재 온도 (선형 보간)
            if it < cool_steps:
                T = T_start + (T_end - T_start) * (it / max(1, cool_steps))
            else:
                T = T_end

            # 1회 MH step 수행
            gamma, _ = self.metropolis_hastings_step(gamma, temperature=T)

            # 샘플 저장 (burn-in 이후, thin 간격마다)
            if it >= burn_in and ((it - burn_in) % thin == 0):
                samples.append(gamma.copy())

            # 주기적으로 상태 출력
            if verbose and (it + 1) % 5000 == 0:
                acc = self.n_accepted / self.n_proposals if self.n_proposals > 0 else 0.0
                print(f"Iter {it+1:,}: acc_rate={acc:.3f}, |gamma|={np.sum(gamma)}")

        # ----- 결과 정리 -----
        acc_rate = self.n_accepted / self.n_proposals if self.n_proposals > 0 else 0.0
        results = {
            "samples": samples,
            "acceptance_rate": acc_rate,
            "last_gamma": gamma,  # 다음 단계 초기값으로 사용 가능
        }
        return results

    def get_inclusion_probabilities(self, samples):
        if not samples: return np.zeros(self.p, dtype=float)
        return np.mean(np.asarray(samples, dtype=int), axis=0)


def main():
    X = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\X1.txt")
    y = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\y1.txt")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)  # 이 정도만

    print(f"X shape: {X.shape} → (n={X.shape[0]}, p={X.shape[1]})")
    print(f"y shape: {y.shape} → (n={y.shape[0]})")

    model = HybridCBS(
        X, y,
        phi=0.9,
        cbs_phi=0.5,
        shrinkage_lambda=None,
        prior_inclusion_prob=100 / X.shape[1],   # 0.01로 완화
        use_bernoulli_prior=True,
        H_gamma=5.0,                             # prior variance 증가로 신호 억제 완화
        nu=3, lamb=1.0,
        random_state=123,
    )

    xy = (X - X.mean(0)) / X.std(0, ddof=0)
    xy = np.nan_to_num(xy, nan=0.0); xy[xy==0] = 0.0
    yz = (y - y.mean()) / (y.std() if y.std()>0 else 1.0)
    init_scores = np.abs(xy.T @ yz)
    init_idx = np.argsort(-init_scores)[:10]
    init_gamma = np.zeros(X.shape[1], dtype=int)
    init_gamma[init_idx] = 1

    results = model.run_mcmc(
        n_iterations=400_000,
        burn_in=40_000,
        thin=10,
        T_start=5.0, T_end=1.5,
        init_gamma=init_gamma,
        verbose=True,
    )


    samples = results["samples"]
    acc_rate = results["acceptance_rate"]
    print(f"총 샘플 수 = {len(samples)}, 수용률 = {acc_rate:.3f}")

    if samples:
        inc = model.get_inclusion_probabilities(samples)
        tau = 0.2
        selected = np.where(inc >= tau)[0]
        print(f"τ={tau} 기준 선택 변수 개수 = {len(selected)}")
        print(selected[:50])

        log_posts = [model.log_posterior_probability(g) for g in samples]
        map_idx = int(np.argmax(log_posts))
        map_sel = np.where(samples[map_idx] == 1)[0]
        print(f"MAP 선택 변수 개수 = {len(map_sel)}")

    if samples:
        inc = model.get_inclusion_probabilities(samples)
        tau = 0.2
        selected = np.where(inc >= tau)[0]
        print(f"τ={tau} 기준 선택 변수 개수 = {len(selected)}")
        print("선택 변수 상위 20개:", selected[:20])

        print("\n포함확률 상위 20개:")
        for j in np.argsort(-inc)[:20]:
            print(f"var {j:5d}: {inc[j]:.3f}")
        

if __name__ == "__main__":
    main()
