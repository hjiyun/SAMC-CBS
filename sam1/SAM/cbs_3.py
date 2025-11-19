# 파일명: hybrid_cbs_logit_practical.py
import numpy as np
from numpy.linalg import cholesky, LinAlgError, solve


class HybridCBSLogit:
    """
    Practical Hybrid-CBS for logistic regression
    - 로지스틱(0/1) y에 맞춘 실용 버전
    - SIS + CBS(논문 방향: add에서 argmin, del에서 argmax) + SSVS
    - y 기반 add 제안도 일부 섞어서 true block 근처를 더 잘 보도록 설계
    """

    def __init__(self, X, y,
                 random_state=123,
                 screen_top=600,      # SIS: 상위 몇 개까지 남길지
                 phi=0.9,             # CBS vs SSVS mixture 비율 (CBS 비율)
                 max_vars=150,        # 한 모델에 허용할 최대 변수 수
                 prior_pi=None,       # Bernoulli(pi) prior의 pi
                 H=100.0,             # beta ~ N(0, H I) 의 분산 (예전 1000보다 조금 더 shrink)
                 y_add_prob=0.3       # CBS-add에서 y기반 add를 쓸 확률
                 ):
        rng = np.random.default_rng(random_state)
        self.rng = rng

        # ---------------------------
        # 1) 표준화 / 타깃 준비
        # ---------------------------
        X = np.asarray(X, float)
        y = np.asarray(y, float)

        Xm = X.mean(axis=0, keepdims=True)
        Xs = X.std(axis=0, keepdims=True)
        Xs[Xs < 1e-12] = 1.0
        Xz = (X - Xm) / Xs  # sample × p

        # 로지스틱: 반드시 0/1 y
        if not np.all(np.isin(y, [0., 1.])):
            yb = (y > 0.5).astype(float)
        else:
            yb = y.copy()

        yc = yb - yb.mean()  # 중심화(스크리닝용)
        self.Xz_full = Xz
        self.yb = yb
        self.yc = yc
        self.n, self.p = Xz.shape

        # ---------------------------
        # 2) SIS: |cor(y, X)| 상위 screen_top 개만 남김
        # ---------------------------
        # corr ≈ Xz^T yc / (n-1)
        scores = np.abs(Xz.T @ yc) / (self.n - 1.0)
        m = min(screen_top, self.p)
        sel = np.argsort(-scores)[:m]

        self.screen_idx = sel              # 원래 p 기준 index
        Xs = Xz[:, sel]                    # sample × m
        self.Xs = Xs
        self.m = m

        # CBS/SSVS proposal에서 사용할 상관 행렬 및 y corr
        # sample correlation: Corr ≈ (X^T X)/(n-1)
        self.Cs = (Xs.T @ Xs) / (self.n - 1.0)        # m × m
        self.XsTy_center = Xs.T @ yc                  # m 길이

        # ---------------------------
        # 3) prior / tuning 파라미터
        # ---------------------------
        self.max_vars = int(max_vars)
        self.phi = float(phi)
        self.H = float(H)
        self.y_add_prob = float(y_add_prob)

        if prior_pi is None:
            # true ~50개 정도라는 가정 기반
            prior_pi = min(0.25, max(1e-8, 50.0 / self.m))
        self.prior_pi = float(prior_pi)

    # ------------------------------------------------
    # CBS proposal (논문 방향: add는 argmin, del은 argmax)
    # + y기반 add 섞기
    # ------------------------------------------------
    def _cbs_proposal(self, gamma):
        g = gamma.copy()
        I = np.where(g == 1)[0]
        E = np.where(g == 0)[0]
        k = len(I)

        target_k = 50  # 대략 true(50) + 여유

        # move 타입 결정
        if k == 0:
            move = "add"
        elif k < target_k:
            u = self.rng.random()
            move = "add" if u < 0.7 else ("swap" if u < 0.95 else "del")
        elif k > target_k:
            u = self.rng.random()
            move = "del" if u < 0.6 else ("swap" if u < 0.9 else "add")
        else:
            u = self.rng.random()
            move = "add" if u < 1/3 else ("del" if u < 2/3 else "swap")

        # Corr matrix
        C = self.Cs

        # ---- ADD ----
        if move == "add":
            if len(E) == 0:
                return g

            # (1) 아직 아무것도 없으면 y와 상관이 가장 큰 변수부터
            if len(I) == 0:
                j = E[np.argmax(np.abs(self.XsTy_center[E]))]
                g[j] = 1
                return g

            # (2) y 기반 add를 일정 확률로
            if self.rng.random() < self.y_add_prob:
                j = E[np.argmax(np.abs(self.XsTy_center[E]))]
                g[j] = 1
                return g

            # (3) CBS 논문식: base와 가장 "덜" 상관된 변수 추가 (argmin)
            base = self.rng.choice(I)
            c = np.abs(C[base, E])
            j = E[np.argmin(c)]
            g[j] = 1
            return g

        # ---- DELETE ----
        elif move == "del":
            if len(I) == 0:
                return g
            if len(I) == 1:
                g[I[0]] = 0
                return g

            # base와 가장 "강하게" 상관된 변수를 지우는 CBS 논문식 (argmax)
            base = self.rng.choice(I)
            others = I[I != base]
            c = np.abs(C[base, others])
            j_del = others[np.argmax(c)]
            g[j_del] = 0
            return g

        # ---- SWAP ----
        else:
            if len(I) == 0 or len(E) == 0:
                return g

            # 먼저 del: base와 가장 높은 corr 가진 변수 제거
            base = self.rng.choice(I)
            if len(I) > 1:
                others = I[I != base]
                c = np.abs(C[base, others])
                j_del = others[np.argmax(c)]
            else:
                j_del = base
            g[j_del] = 0

            # 그 다음 add: 현재 포함 변수 중 하나와 가장 덜 상관된 변수 추가
            I_after = np.where(g == 1)[0]
            E_after = np.where(g == 0)[0]
            if len(E_after) == 0:
                return g
            if len(I_after) == 0:
                # 다시 y 기반 add
                j_add = E_after[np.argmax(np.abs(self.XsTy_center[E_after]))]
                g[j_add] = 1
                return g

            base2 = self.rng.choice(I_after)
            c2 = np.abs(C[base2, E_after])
            j_add = E_after[np.argmin(c2)]
            g[j_add] = 1
            return g

    # ------------------------------------------------
    # SSVS-like single flip
    # ------------------------------------------------
    def _ssvs_proposal(self, gamma):
        g = gamma.copy()
        j = self.rng.integers(0, len(g))
        g[j] = 1 - g[j]
        return g

    # ------------------------------------------------
    # 로그 주변우도 (logistic, Laplace approx)
    # ------------------------------------------------
    def _log_marginal_logistic(self, gamma):
        idx = np.where(gamma == 1)[0]
        k = len(idx)
        n = self.n

        # empty model: intercept-only
        if k == 0:
            p0 = self.yb.mean()
            eps = 1e-12
            return np.sum(self.yb * np.log(p0 + eps) +
                          (1 - self.yb) * np.log(1 - p0 + eps))

        Xg = self.Xs[:, idx]         # n × k
        beta = np.zeros(k)

        # Newton-Raphson for penalized log posterior mode
        for _ in range(8):
            z = Xg @ beta
            # 안정적인 sigmoid
            z_clipped = np.clip(z, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z_clipped))
            W = p * (1 - p) + 1e-6
            # K = X^T W X + H^{-1}I
            XTW = Xg.T * W  # (k×n) = (k×n) * (n,)
            K = XTW @ Xg + (1.0 / self.H) * np.eye(k)

            try:
                L = cholesky(K)
            except LinAlgError:
                return -np.inf

            # gradient (w.r.t. beta)
            g = Xg.T @ (self.yb - p) - (1.0 / self.H) * beta
            delta = solve(L.T, solve(L, g))
            beta += delta
            if np.max(np.abs(delta)) < 1e-4:
                break

        # log-likelihood at mode
        z = Xg @ beta
        z_clipped = np.clip(z, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z_clipped))
        eps = 1e-12
        loglik = np.sum(self.yb * np.log(p + eps) +
                        (1 - self.yb) * np.log(1 - p + eps))

        # Laplace correction term ( |H^{-1} + X^T W X| )
        try:
            # L은 마지막 Newton에서의 Cholesky(K)
            logdetK = 2.0 * np.sum(np.log(np.diag(L)))
        except UnboundLocalError:
            return -np.inf

        # prior: beta ~ N(0, H I)
        quad = (beta @ beta) / (2.0 * self.H)

        # log marginal up to constant
        return loglik - quad - 0.5 * logdetK

    # ------------------------------------------------
    # gamma prior (independent Bernoulli)
    # ------------------------------------------------
    def _log_prior(self, gamma):
        k = int(np.sum(gamma))
        p = len(gamma)
        pi = np.clip(self.prior_pi, 1e-8, 1 - 1e-8)
        return k * np.log(pi) + (p - k) * np.log(1.0 - pi)

    def _log_post(self, gamma):
        lm = self._log_marginal_logistic(gamma)
        if not np.isfinite(lm):
            return -np.inf
        return lm + self._log_prior(gamma)

    # ------------------------------------------------
    # MH step: CBS (phi 비율) + SSVS
    # ------------------------------------------------
    def step(self, gamma):
        if self.rng.random() < self.phi:
            prop = self._cbs_proposal(gamma)
        else:
            prop = self._ssvs_proposal(gamma)

        if np.sum(prop) > self.max_vars:
            return gamma, False

        lp_c = self._log_post(gamma)
        lp_p = self._log_post(prop)

        if np.log(self.rng.random()) < (lp_p - lp_c):
            return prop, True
        return gamma, False

    # ------------------------------------------------
    # 전체 run
    # ------------------------------------------------
    def run(self, n_iter=50000, burn=5000, thin=20, init_k=30):
        # 초기 gamma: y와 corr 큰 변수 기준
        idx0 = np.argsort(-np.abs(self.XsTy_center))[:init_k]
        g = np.zeros(self.m, dtype=int)
        g[idx0] = 1

        samples = []
        acc = 0
        props = 0

        for it in range(n_iter):
            props += 1
            g, ok = self.step(g)
            acc += int(ok)

            if it >= burn and ((it - burn) % thin == 0):
                samples.append(g.copy())

            if (it + 1) % 5000 == 0:
                print(f"Iter {it+1:,}: acc_rate={acc/props:.3f}, |gamma|={np.sum(g)}")

        acc_rate = acc / props if props > 0 else 0.0
        return {"samples": samples, "accept_rate": acc_rate, "last_gamma": g}

    # ------------------------------------------------
    # 결과 처리
    # ------------------------------------------------
    @staticmethod
    def inclusion_prob(samples):
        if not samples:
            return np.array([])
        arr = np.asarray(samples, int)
        return arr.mean(axis=0)

    def selected_global_indices(self, mask):
        return self.screen_idx[np.where(mask == 1)[0]]


# ------------------------------------------------
# main 예시: 저장해 둔 logistic X, y, true_idx 사용
# ------------------------------------------------
def main():
    # 경로는 사용자 환경에 맞게 수정
    X = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\X_lo.txt")
    y = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\y_lo.txt")
    true_idx = np.loadtxt(
        r"C:\Users\julie\Desktop\sam\data\true_signal_indices_lo.txt",
        dtype=int
    ) - 1  # 1-based → 0-based

    print(f"데이터 크기: X={X.shape}, y={y.shape}, 진짜 신호 개수={len(true_idx)}")

    model = HybridCBSLogit(
        X, y,
        random_state=123,
        screen_top=1200,   # 필요하면 400~800 사이에서 조정
        phi=0.9,
        max_vars=150,
        prior_pi=None,    # 기본 = min(0.25, 50/m)
        H=400,
        y_add_prob=0.9
    )
    
    sel = model.screen_idx
    true_in_sis = np.intersect1d(sel, true_idx)
    print(f"SIS에서 살아남은 true 변수 수: {len(true_in_sis)} / {len(true_idx)}")
    print("true_in_sis:", true_in_sis)
    
    res = model.run(
        n_iter=80000,
        burn=10000,
        thin=20,
        init_k=40
    )

    samples = res["samples"]
    inc = model.inclusion_prob(samples)
    # top-50 PIP 기준 선택
    top_k = 50
    idx_sorted = np.argsort(-inc)          # 포함확률 내림차순 정렬 (local index 기준)
    top_local = idx_sorted[:top_k]         # local index (0 ~ m-1)
    sel_global_top = model.screen_idx[top_local]   # 원래 p 기준 index

    hit_top = len(set(sel_global_top) & set(true_idx))
    print("\n[Top-50 PIP 기준]")
    print(f"선택 변수 수: {len(sel_global_top)}")
    print(f"진짜 신호 맞춘 개수: {hit_top} / {len(true_idx)}")
    print("Top-50 중 앞 20개 index:")
    print(sel_global_top[:20])


    # threshold는 일단 0.2 정도로 시작, 필요하면 0.1도 실험
    tau = 0.2
    sel_mask = (inc >= tau).astype(int)
    sel_global = model.selected_global_indices(sel_mask)

    hit = len(set(sel_global) & set(true_idx))
    print("\n==== 결과 요약 ====")
    print(f"수용률: {res['accept_rate']:.3f}")
    print(f"선택 변수 개수: {len(sel_global)}")
    print(f"진짜 신호 맞춘 개수: {hit} / {len(true_idx)}")

    print("\n상위 20개 포함확률:")
    top = np.argsort(-inc)[:20]
    for j in top:
        print(f"var {model.screen_idx[j]:5d}: {inc[j]:.3f}")


if __name__ == "__main__":
    main()

