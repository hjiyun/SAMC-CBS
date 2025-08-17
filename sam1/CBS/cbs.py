"""
Complete Hybrid Correlation-Based Search (CBS) with Metropolis–Hastings
- Deterministic(논문 그대로) / Probabilistic(가중 선택) 모드 지원
- |I|=1에서도 del 허용 (swap은 |I|>1일 때만)
- q(γ'|γ) = φ q_CBS + (1-φ) q_SSVS  (SSVS는 정확히 한 변수 flip)
- 안전한 상관행렬 계산(_safe_corrcoef), p=1 테스트 안전 처리
"""

import numpy as np
from scipy.special import gammaln
import warnings

# ----------------------------- Utilities ----------------------------- #
def _safe_corrcoef(X: np.ndarray) -> np.ndarray:
    """
    열(특징) 상관행렬을 안전하게 계산
    X: (n, p) ndarray
    return: (p, p) ndarray
    """
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    n, p = X.shape
    if p == 1:
        return np.ones((1, 1), dtype=float)
    R = np.corrcoef(X.T)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(R, 1.0)
    return R


# --------------------------- HybridCBS Class -------------------------- #
class HybridCBS:
    """
    Complete Hybrid Correlation-Based Search (CBS) with Metropolis–Hastings
    """

    def __init__(
        self,
        X,
        y,
        correlation_matrix=None,
        phi=0.9,
        shrinkage_lambda=0.1,
        prior_inclusion_prob=0.5,
        use_bernoulli_prior=False,
        probabilistic_selection=False,
        H_gamma=1.0,
        nu=1.0,
        lamb=1.0,
        random_state=None,
    ):
        """
        X: (n, p) 예측변수 행렬
        y: (n,) 반응변수 벡터
        phi: CBS/SSVS 혼합비율 (0~1)
        shrinkage_lambda: 상관행렬 수축계수
        prior_inclusion_prob: 베르누이 prior에서 포함확률
        use_bernoulli_prior: True면 베르누이 포함항 추가
        probabilistic_selection: CBS 선택방식 (False=결정적, True=확률적)
        H_gamma: prior covariance 행렬 또는 스칼라
        nu, lamb: Inverse Gamma prior 파라미터
        """
        self.X = np.array(X, dtype=float)
        self.y = np.array(y, dtype=float)
        self.n, self.p = self.X.shape
        self.phi = float(phi)
        self.shrinkage_lambda = float(shrinkage_lambda)
        self.prior_inclusion_prob = float(prior_inclusion_prob)
        self.use_bernoulli_prior = bool(use_bernoulli_prior)
        self.probabilistic_selection = bool(probabilistic_selection)

        self.H_gamma = H_gamma
        self.nu = nu
        self.lamb = lamb

        if random_state is not None:
            np.random.seed(int(random_state))

        # Correlation matrix 생성
        if correlation_matrix is None:
            self.R_original = _safe_corrcoef(self.X)
        else:
            R_in = np.array(correlation_matrix, dtype=float)
            if R_in.ndim != 2 or R_in.shape[0] != R_in.shape[1]:
                raise ValueError("correlation_matrix must be p x p.")
            self.R_original = np.nan_to_num(R_in, nan=0.0)
            np.fill_diagonal(self.R_original, 1.0)

        self.R = self._apply_shrinkage(self.R_original, self.shrinkage_lambda)

        # 사전 계산 값
        self.yty = float(np.dot(self.y, self.y))
        self.Xty = np.dot(self.X.T, self.y)

        self.n_proposals = 0
        self.n_accepted = 0

    # --------------------- Likelihood / Priors --------------------- #
    def _apply_shrinkage(self, R, lambda_shrink):
        """Γ^λ = (1-λ)Γ + λI"""
        return (1.0 - lambda_shrink) * R + lambda_shrink * np.eye(R.shape[0])

    def _maybe_jitter(self, XtX, lam_min=1e-12):
        return XtX + lam_min * np.eye(XtX.shape[0])

    def log_marginal_likelihood(self, gamma, H_gamma=None, nu=None, lamb=None):
        """
        논문 수식 (4)에 기반한 log marginal likelihood 계산

        gamma: (p,) bool/int array → 선택된 변수 표시
        H_gamma: prior covariance (pγ×pγ 행렬 또는 스칼라)
        nu, lamb: Inverse Gamma prior 파라미터
        """
        H_gamma = self.H_gamma if H_gamma is None else H_gamma
        nu = self.nu if nu is None else nu
        lamb = self.lamb if lamb is None else lamb

        gamma = np.array(gamma, dtype=bool)
        Xg = self.X[:, gamma]
        n = self.n
        p_gamma = Xg.shape[1]

        if np.isscalar(H_gamma):
            H_gamma = H_gamma * np.eye(p_gamma)

        # |I_n + Xg Hγ Xg'|
        A = np.eye(n) + Xg @ H_gamma @ Xg.T
        log_det_A = np.linalg.slogdet(A)[1]

        # Kγ = Xg'Xg + Hγ^{-1}
        H_inv = np.linalg.inv(H_gamma)
        K_gamma = Xg.T @ Xg + H_inv
        K_inv = np.linalg.inv(K_gamma)

        # Qγ = νλ + y'(I - XgKγ^{-1}Xg')y
        I_minus_proj = np.eye(n) - Xg @ K_inv @ Xg.T
        Q_gamma = nu * lamb + self.y.T @ I_minus_proj @ self.y
        log_Q = np.log(Q_gamma)

        return -0.5 * log_det_A - ((nu + n) / 2.0) * log_Q

    def log_prior_probability(self, gamma, use_bernoulli_prior=None, pi=None):
        """
        논문 수식 (5) 기반 prior 계산

        gamma: (p,) bool/int array
        use_bernoulli_prior: True면 Bernoulli(π) 항 추가
        pi: 포함확률 (0~1)
        """
        use_bernoulli_prior = self.use_bernoulli_prior if use_bernoulli_prior is None else use_bernoulli_prior
        pi = self.prior_inclusion_prob if pi is None else pi

        gamma = np.array(gamma, dtype=int)
        p_gamma = int(np.sum(gamma))

        if p_gamma == 0:
            return np.log(1.0 / (self.p + 1.0))

        log_binom = (
            gammaln(self.p + 1.0)
            - gammaln(p_gamma + 1.0)
            - gammaln(self.p - p_gamma + 1.0)
        )
        log_prior = -log_binom - np.log(p_gamma)

        if use_bernoulli_prior and pi is not None:
            log_prior += p_gamma * np.log(pi) + (self.p - p_gamma) * np.log(1.0 - pi)

        return log_prior

    def log_posterior_probability(self, gamma, H_gamma=None, nu=None, lamb=None,
                                    use_bernoulli_prior=None, pi=None):
        """
        사후확률 로그값 = 로그 사전확률 + 로그 주변우도
        """
        log_ml = self.log_marginal_likelihood(gamma, H_gamma, nu, lamb)
        log_prior = self.log_prior_probability(gamma, use_bernoulli_prior, pi)
        return log_ml + log_prior


    # --------------------- Proposal Probabilities --------------------- #

    def _available_moves(self, gamma):
        """
        현재 γ에서 가능한 CBS move 집합을 반환.
        - add : |E|>0
        - del : |I|>0   (✅ |I|=1도 허용)
        - swap: |E|>0 and |I|>1
        """
        I = np.where(gamma == 1)[0]
        E = np.where(gamma == 0)[0]
        moves = []
        if len(E) > 0:
            moves.append("add")
        if len(I) > 0:
            moves.append("del")
        if len(E) > 0 and len(I) > 1:
            moves.append("swap")
        return moves

    def proposal_probability(self, gamma_current, gamma_proposed):
        """
        q(γ'|γ) = φ q_CBS(γ'|γ) + (1-φ) q_SSVS(γ'|γ)
        - SSVS는 정확히 하나의 변수 flip (1/p)
        - CBS는 add/del/swap 중 균등(가능한 것들만) 선택한 뒤, 내부 규칙(결정적/확률적)으로 변수 선택
        """
        g_cur = np.array(gamma_current, dtype=int)
        g_pro = np.array(gamma_proposed, dtype=int)

        diff = np.where(g_cur != g_pro)[0]
        n_changes = len(diff)

        # SSVS part: 정확히 하나 flip
        q_ssvs = 0.0
        if n_changes == 1:
            q_ssvs = (1.0 - self.phi) * (1.0 / self.p)

        # CBS part:
        q_cbs = 0.0
        moves = self._available_moves(g_cur)
        if len(moves) == 0:
            return q_ssvs  # no CBS move possible

        # add / del / swap 판단
        
        if n_changes == 1:
            v = diff[0]
            if g_pro[v] == 1:
                # addition
                if "add" in moves:
                    q_cbs = self._cbs_addition_probability(g_cur, v)
            else:
                # deletion
                if "del" in moves:
                    q_cbs = self._cbs_deletion_probability(g_cur, v)
        elif n_changes == 2:
            # swap
            if "swap" in moves:
                q_cbs = self._cbs_swap_probability(g_cur, g_pro)
        else:
            # 0 or >2 changes는 CBS에서 불가능
            q_cbs = 0.0

        return q_cbs + q_ssvs

    def _cbs_addition_probability(self, gamma_current, added_var):
        """
        CBS addition:
        - move 선택: 1/|moves|
        - base i'는 I에서 균등
        - 결정적: |ρ_{i'j}|가 최소인 j들 중 균등
        - 확률적: P(j|i') ∝ (1 - |ρ_{i'j}|)
        - |I|=0 (null)에서는 E에서 균등
        """
        I = np.where(gamma_current == 1)[0]
        E = np.where(gamma_current == 0)[0]
        moves = self._available_moves(gamma_current)
        if "add" not in moves:
            return 0.0

        prob_mv = 1.0 / len(moves)

        # |I|=0 → E 균등
        if len(I) == 0:
            if added_var in E:
                return self.phi * prob_mv * (1.0 / len(E))
            return 0.0

        total = 0.0
        for base in I:
            p_base = 1.0 / len(I)
            corrs = np.abs(self.R[base, E])
            if self.probabilistic_selection:
                w = 1.0 - corrs
                s = w.sum()
                if s <= 0:
                    p = 1.0 / len(E)
                else:
                    w = w / s
                    idx = np.where(E == added_var)[0]
                    if len(idx) == 0:
                        continue
                    p = float(w[idx[0]])
                total += p_base * p
            else:
                m = np.min(corrs)
                cand = E[corrs == m]
                if added_var in cand:
                    total += p_base * (1.0 / len(cand))

        return self.phi * prob_mv * total

    def _cbs_deletion_probability(self, gamma_current, deleted_var):
        """
        CBS deletion:
        - move 선택: 1/|moves|
        - |I|=1 → 그 하나만 삭제 가능 (확률 1)
        - |I|>=2:
            결정적: 최대 상관 후보 중 균등
            확률적: P ∝ |corr|
        """
        I = np.where(gamma_current == 1)[0]
        moves = self._available_moves(gamma_current)
        if "del" not in moves:
            return 0.0
        prob_mv = 1.0 / len(moves)

        if len(I) == 0:
            return 0.0

        # ✅ |I|=1 특례
        if len(I) == 1:
            return self.phi * prob_mv * (1.0 if deleted_var == I[0] else 0.0)

        total = 0.0
        for base in I:
            p_base = 1.0 / len(I)
            others = I[I != base]
            if len(others) == 0:
                continue
            corrs = np.abs(self.R[base, others])
            if self.probabilistic_selection:
                w = corrs
                s = w.sum()
                if s <= 0:
                    p = 1.0 / len(others)
                else:
                    w = w / s
                    idx = np.where(others == deleted_var)[0]
                    if len(idx) == 0:
                        continue
                    p = float(w[idx[0]])
                total += p_base * p
            else:
                M = np.max(corrs)
                cand = others[corrs == M]
                if deleted_var in cand:
                    total += p_base * (1.0 / len(cand))

        return self.phi * prob_mv * total

    def _cbs_swap_probability(self, gamma_current, gamma_proposed):
        """
        CBS swap: del 후 add (base 변수 선택 포함)
        """
        I = np.where(gamma_current == 1)[0]
        E = np.where(gamma_current == 0)[0]
        moves = self._available_moves(gamma_current)
        if "swap" not in moves:
            return 0.0

        prob_mv = 1.0 / len(moves)

        diff = np.where(gamma_current != gamma_proposed)[0]
        if len(diff) != 2:
            return 0.0

        deleted_var = None
        added_var = None
        for idx in diff:
            if gamma_current[idx] == 1 and gamma_proposed[idx] == 0:
                deleted_var = idx
            elif gamma_current[idx] == 0 and gamma_proposed[idx] == 1:
                added_var = idx
        if deleted_var is None or added_var is None:
            return 0.0

        total = 0.0
        # 1) del(base1) → j' (=deleted_var)
        for base1 in I:
            p_base1 = 1.0 / len(I)
            others = I[I != base1]
            if len(others) == 0:
                continue
            corrs_del = np.abs(self.R[base1, others])

            if self.probabilistic_selection:
                w_del = corrs_del
                s_del = w_del.sum()
                if s_del <= 0:
                    p_del = 1.0 / len(others)
                else:
                    w_del = w_del / s_del
                    idx = np.where(others == deleted_var)[0]
                    if len(idx) == 0:
                        continue
                    p_del = float(w_del[idx[0]])
            else:
                M = np.max(corrs_del)
                cand_del = others[corrs_del == M]
                if deleted_var not in cand_del:
                    continue
                p_del = 1.0 / len(cand_del)

            # 2) add(base2) → j (=added_var), del 이후 상태에서
            I_after = I[I != deleted_var]
            E_after = np.append(E, deleted_var)

            if len(I_after) == 0:
                # null-like: E_after 균등
                if added_var in E_after:
                    p_add = 1.0 / len(E_after)
                    total += p_base1 * p_del * p_add
                continue

            for base2 in I_after:
                p_base2 = 1.0 / len(I_after)
                corrs_add = np.abs(self.R[base2, E_after])
                if self.probabilistic_selection:
                    w_add = 1.0 - corrs_add
                    s_add = w_add.sum()
                    if s_add <= 0:
                        p_add_given = 1.0 / len(E_after)
                    else:
                        w_add = w_add / s_add
                        idx2 = np.where(E_after == added_var)[0]
                        if len(idx2) == 0:
                            continue
                        p_add_given = float(w_add[idx2[0]])
                else:
                    m = np.min(corrs_add)
                    cand_add = E_after[corrs_add == m]
                    if added_var not in cand_add:
                        continue
                    p_add_given = 1.0 / len(cand_add)

                total += p_base1 * p_del * p_base2 * p_add_given

        return self.phi * prob_mv * total

    # --------------------------- Moves & MH --------------------------- #

    def cbs_move(self, gamma, move_type="auto"):
        """
        CBS move 생성 (available_moves 로 제한)
        - move_type='auto'면 가능한 move 중 균등 선택
        """
        gamma = np.array(gamma, dtype=int)
        I = np.where(gamma == 1)[0]
        E = np.where(gamma == 0)[0]

        moves = self._available_moves(gamma)
        if len(moves) == 0:
            return gamma.copy()

        if move_type == "auto":
            mv = np.random.choice(moves)
        else:
            if move_type not in moves:
                return gamma.copy()
            mv = move_type

        if mv == "add":
            return self._addition_move(gamma.copy(), I, E)
        elif mv == "del":
            return self._deletion_move(gamma.copy(), I, E)
        else:  # swap
            return self._swap_move(gamma.copy(), I, E)

    def _addition_move(self, gamma, I, E):
        if len(E) == 0:
            return gamma
        if len(I) == 0:
            # null → 아무나 추가
            j = int(np.random.choice(E))
            gamma[j] = 1
            return gamma

        base = int(np.random.choice(I))
        corrs = np.abs(self.R[base, E])

        if self.probabilistic_selection:
            w = 1.0 - corrs
            s = w.sum()
            if s <= 0:
                j = int(np.random.choice(E))
            else:
                w = w / s
                j = int(np.random.choice(E, p=w))
        else:
            m = np.min(corrs)
            cand = E[corrs == m]
            j = int(np.random.choice(cand))

        gamma[j] = 1
        return gamma

    def _deletion_move(self, gamma, I, E):
        if len(I) == 0:
            return gamma

        # ✅ |I|=1이면 그 하나 지움
        if len(I) == 1:
            gamma[I[0]] = 0
            return gamma

        base = int(np.random.choice(I))
        others = I[I != base]
        if len(others) == 0:
            return gamma
        corrs = np.abs(self.R[base, others])

        if self.probabilistic_selection:
            w = corrs
            s = w.sum()
            if s <= 0:
                j = int(np.random.choice(others))
            else:
                w = w / s
                j = int(np.random.choice(others, p=w))
        else:
            M = np.max(corrs)
            cand = others[corrs == M]
            j = int(np.random.choice(cand))

        gamma[j] = 0
        return gamma

    def _swap_move(self, gamma, I, E):
        if len(I) <= 1 or len(E) == 0:
            return gamma
        # del → add
        g1 = self._deletion_move(gamma.copy(), I, E)
        I1 = np.where(g1 == 1)[0]
        E1 = np.where(g1 == 0)[0]
        g2 = self._addition_move(g1, I1, E1)
        return g2

    def ssvs_move(self, gamma):
        gamma = np.array(gamma, dtype=int)
        j = int(np.random.choice(self.p))
        gamma[j] = 1 - gamma[j]
        return gamma

    def hybrid_proposal(self, gamma):
        if np.random.random() < self.phi:
            return self.cbs_move(gamma, "auto")
        else:
            return self.ssvs_move(gamma)

    def compute_log_acceptance_probability(self, gamma_current, gamma_proposed):
        log_pi_cur = self.log_posterior_probability(gamma_current)
        log_pi_pro = self.log_posterior_probability(gamma_proposed)

        q_fwd = self.proposal_probability(gamma_current, gamma_proposed)
        q_bwd = self.proposal_probability(gamma_proposed, gamma_current)

        if q_fwd == 0.0 or q_bwd == 0.0 or not np.isfinite(log_pi_pro):
            return -np.inf

        return (log_pi_pro + np.log(q_bwd)) - (log_pi_cur + np.log(q_fwd))

    def metropolis_hastings_step(self, gamma_current):
        self.n_proposals += 1
        gamma_proposed = self.hybrid_proposal(gamma_current)
        log_alpha = self.compute_log_acceptance_probability(gamma_current, gamma_proposed)
        alpha = min(1.0, float(np.exp(log_alpha))) if np.isfinite(log_alpha) else 0.0
        if np.random.random() < alpha:
            self.n_accepted += 1
            return gamma_proposed, True
        else:
            return gamma_current, False

    # --------------------- Diagnostics & Sampling --------------------- #

    def verify_detailed_balance(self, gamma1, gamma2, tol=1e-10):
        """
        MH 상세평형: π(γ1) q(γ2|γ1) α(γ1→γ2) == π(γ2) q(γ1|γ2) α(γ2→γ1)
        """
        logpi1 = self.log_posterior_probability(gamma1)
        logpi2 = self.log_posterior_probability(gamma2)

        q12 = self.proposal_probability(gamma1, gamma2)
        q21 = self.proposal_probability(gamma2, gamma1)

        if q12 == 0.0 and q21 == 0.0:
            return True, 0.0
        if q12 == 0.0 or q21 == 0.0 or not np.isfinite(logpi1) or not np.isfinite(logpi2):
            return False, np.inf

        # α(γ1→γ2)
        logr12 = (logpi2 + np.log(q21)) - (logpi1 + np.log(q12))
        a12 = 1.0 if logr12 >= 0 else np.exp(logr12)

        # α(γ2→γ1)
        logr21 = -logr12
        a21 = 1.0 if logr21 >= 0 else np.exp(logr21)

        left = np.exp(logpi1) * q12 * a12
        right = np.exp(logpi2) * q21 * a21

        if left == 0.0 and right == 0.0:
            return True, 0.0
        rel_err = abs(left - right) / max(left, right)
        return rel_err < tol, rel_err


    def run_mcmc(self, n_iterations, gamma_init=None, burn_in=1000, thin=1):
        if gamma_init is None:
            gamma_cur = np.zeros(self.p, dtype=int)
        else:
            gamma_cur = np.array(gamma_init, dtype=int)

        samples = []
        log_posts = []

        for it in range(n_iterations):
            gamma_cur, _ = self.metropolis_hastings_step(gamma_cur)
            if it >= burn_in and ((it - burn_in) % thin == 0):
                samples.append(gamma_cur.copy())
                log_posts.append(self.log_posterior_probability(gamma_cur))

        acc_rate = self.n_accepted / self.n_proposals if self.n_proposals > 0 else 0.0
        return {
            "samples": samples,
            "log_posteriors": log_posts,
            "acceptance_rate": acc_rate,
            "n_proposals": self.n_proposals,
            "n_accepted": self.n_accepted,
        }

    def get_inclusion_probabilities(self, samples):
        if len(samples) == 0:
            return np.zeros(self.p, dtype=float)
        S = np.array(samples, dtype=int)
        return np.mean(S, axis=0)

# ----------------------------- Demo / Tests ----------------------------- #

def generate_synthetic_data(n=100, p=20, true_beta=None, noise_std=1.0, correlation=0.5):
    """
    상관된 X, 희소 β로부터 (X,y) 생성
    """
    rng = np.random.default_rng(42)
    # 공분산 (등방 + 상수상관)
    Sigma = correlation * np.ones((p, p)) + (1.0 - correlation) * np.eye(p)
    X = rng.multivariate_normal(np.zeros(p), Sigma, size=n)

    # 표준화(열 기준)
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    if true_beta is None:
        true_beta = np.zeros(p)
        base = [2.0, -1.5, 1.0, -2.0, 1.5]
        k = min(len(base), p)
        true_beta[:k] = base[:k]
    y = X.dot(true_beta) + noise_std * rng.standard_normal(n)
    return X, y, true_beta



if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=120)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    print("=== PAPER-EXACT CBS IMPLEMENTATION ===")

    # 데이터 준비
    n, p = 30, 4
    X, y, true_beta = generate_synthetic_data(n, p, correlation=0.3)

    for mode_name, prob_sel, seed in [
        ("DETERMINISTIC", False, 42),
        ("PROBABILISTIC", True, 43),
    ]:
        print("\n" + "=" * 50)
        print(f"TESTING {mode_name} MODE")
        print("=" * 50)

        # HybridCBS 객체 생성
        cbs = HybridCBS(
            X, y,
            phi=0.65,                 # CBS 비중
            shrinkage_lambda=0.2,     # 상관행렬 수축
            use_bernoulli_prior=True, # 희소 prior 활성화
            prior_inclusion_prob=0.15,# Bernoulli prior π
            H_gamma=1.0,              # prior covariance 스칼라
            nu=1.0,                   # Inverse Gamma ν
            lamb=1.0,                 # Inverse Gamma λ
            probabilistic_selection=prob_sel,
            random_state=seed
        )
        # 초기 변수 랜덤 선택
        # add/del/swap
        gamma_null = np.zeros(p, dtype=int)
        gamma_single = gamma_null.copy()
        gamma_single[0] = 1
        q_ns = cbs.proposal_probability(gamma_null, gamma_single)
        print(f"(1) q(null→single) = {q_ns:.6f} (expected {1.0/p:.6f})")

        
        gamma_double = gamma_single.copy()
        gamma_double[1] = 1
        bal, err = cbs.verify_detailed_balance(gamma_single, gamma_double)
        print(f"(2) Detailed balance single↔double: {bal}, err={err:.2e}")

        # (3) 간단 MCMC
        res = cbs.run_mcmc(n_iterations=1500, burn_in=300, thin=2)
        print(f"(3) MCMC acceptance rate: {res['acceptance_rate']:.3f} (target 0.15~0.8 권장)")
        incl = cbs.get_inclusion_probabilities(res["samples"])
        print(f"(4) Inclusion probs: {[f'{x:.2f}' for x in incl]}")
