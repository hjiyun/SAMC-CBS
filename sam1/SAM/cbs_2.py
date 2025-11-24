# 파일명: hybrid_cbs_fixed.py
import numpy as np
from numpy.linalg import cholesky, LinAlgError, solve

class HybridCBSFixed:
    def __init__(self, X, y, *, random_state=123, screen_top=500,
                 phi=0.9, cbs_phi=0.5, max_vars=80,
                 prior_pi=None, likelihood='logistic',   # 'gaussian' or 'logistic'
                 H=1000.0, nu=3.0, lamb=1.0):

        rng = np.random.default_rng(random_state)
        self.rng = rng

        # --- 표준화/타깃 준비 ---
        X = np.asarray(X, float)
        y = np.asarray(y, float)

        Xm = X.mean(0, keepdims=True)
        Xs = X.std(0, keepdims=True); Xs[Xs<1e-12] = 1.0
        Xz = (X - Xm)/Xs

        # 연속형용 z-스코어(yz)는 가우시안에서만 사용
        ym = y.mean(); ys = y.std() if y.std()>1e-12 else 1.0
        yz = (y - ym)/ys

        # 로지스틱용: 반드시 0/1 사용
        # (필요 시 안전 캐스팅: 임계값 0.5)
        yb = (y > 0.5).astype(float) if not np.all(np.isin(y, [0.,1.])) else y.copy()
        yc = yb - yb.mean()  # 스크리닝용 중심화(포인트-바이시리얼 상관과 동일 스케일)

        self.Xz_full = Xz
        self.yz = yz          # 가우시안 전용
        self.yb = yb          # 로지스틱 전용(0/1)
        self.yc = yc          # 스크리닝 전용(중심화)
        self.n, self.p = Xz.shape

        # --- SIS: |X^T (y_center)| 상위 m개 선별 ---
        m = min(screen_top, self.p)
        scores = np.abs(Xz.T @ self.yc)       # !!! 변경: yz 대신 yc(이진 중심화)
        sel = np.argsort(-scores)[:m]
        self.screen_idx = sel
        Xs = Xz[:, sel]
        self.Xs = Xs
        self.m = m

        # --- Gram(Xs) 및 Xᵀy 캐시 ---
        self.Gs = Xs.T @ Xs
        # 가우시안 경로용: Xᵀyz, 로지스틱 경로용: Xᵀ(yc) (초기화/히유리스틱용)
        self.XsTy_gauss = Xs.T @ self.yz
        self.XsTy_center = Xs.T @ self.yc

        # --- 파라미터 ---
        self.max_vars = int(max_vars)
        self.phi = float(phi)
        self.cbs_phi = float(cbs_phi)
        self.likelihood = likelihood
        self.H = float(H); self.nu = float(nu); self.lamb = float(lamb)

        if prior_pi is None:
            prior_pi = min(0.25, max(1e-8, 50.0 / m))  # 안전 클리핑(ε)
        self.prior_pi = float(prior_pi)

    # ---------------------------
    # CBS 및 SSVS 제안
    # ---------------------------
    def _cbs_proposal(self, gamma):
        g = gamma.copy()
        I = np.where(g==1)[0]; E = np.where(g==0)[0]
        k = len(I)
        # 목표 크기(경험적): 신호수(≈50) + 여유 → 80~120 권장
        target_k = 100

        # 상태-의존 move 확률
        if k == 0:
            move = "add"
        elif k < target_k:
            # add 크게: 0.75, swap 0.20, del 0.05
            u = self.rng.random()
            move = "add" if u < 0.75 else ("swap" if u < 0.95 else "del")
        elif k > target_k:
            # del 크게: 0.60, swap 0.30, add 0.10
            u = self.rng.random()
            move = "del" if u < 0.60 else ("swap" if u < 0.90 else "add")
        else:
            # 균형
            u = self.rng.random()
            move = "add" if u < 1/3 else ("del" if u < 2/3 else "swap")

        if move=="add":
            if len(E)==0: return g
            if len(I)==0:
                # 초기 add는 y와의 상관이 큰 변수 우선 (중심화 기준)
                j = E[np.argmax(np.abs(self.XsTy_center[E]))]
                g[j]=1; return g
            base = self.rng.choice(I)
            c = self.Gs[:, base] / (self.n - 1)
            j = E[np.argmax(np.abs(c[E]))]
            g[j]=1; return g

        elif move=="del":
            if len(I)==0: return g
            if len(I)==1:
                g[I[0]]=0; return g
            base = self.rng.choice(I)
            others = I[I!=base]
            c = (self.Gs[others, base]) / (self.n - 1)
            j_del = others[np.argmax(np.abs(c))]
            g[j_del]=0; return g

        else:  # swap
            if len(I)==0 or len(E)==0: return g
            base = self.rng.choice(I)
            if len(I)>1:
                others = I[I!=base]
                c = (self.Gs[others, base]) / (self.n - 1)
                j_del = others[np.argmax(np.abs(c))]
            else:
                j_del = base
            g[j_del]=0
            I_after = np.where(g==1)[0]
            base2 = self.rng.choice(I_after) if len(I_after)>0 else base
            c2 = self.Gs[:, base2] / (self.n - 1)
            E = np.where(g==0)[0]
            j_add = E[np.argmax(np.abs(c2[E]))]
            g[j_add]=1
            return g

    def _ssvs_proposal(self, gamma):
        g = gamma.copy()
        j = self.rng.integers(0, len(g))
        g[j] = 1 - g[j]
        return g

    # ---------------------------
    # 주변우도 계산 (가우시안/로지스틱)
    # ---------------------------
    def _log_marginal(self, gamma):
        idx = np.where(gamma==1)[0]
        k = len(idx); n = self.n
        if k==0:
            if self.likelihood == 'gaussian':
                Q = max(self.nu*self.lamb + float(self.yz.T @ self.yz), 1e-8)
                return -((self.nu+n)/2.0)*np.log(Q)
            else:
                # 로지스틱: 상수모형(베타=0) 근사 로그우도
                p0 = self.yb.mean()
                eps = 1e-12
                return np.sum(self.yb*np.log(p0+eps) + (1-self.yb)*np.log(1-p0+eps))

        XgTXg = self.Gs[np.ix_(idx, idx)]
        if self.likelihood == 'gaussian':
            K = XgTXg + (1.0/self.H)*np.eye(k)
            try:
                L = cholesky(K)
            except LinAlgError:
                return -np.inf
            XgTy = self.XsTy_gauss[idx]
            beta_hat = solve(L.T, solve(L, XgTy))
            resid = self.yz - (self.Xs[:, idx] @ beta_hat)
            Q = max(self.nu*self.lamb + float(resid.T @ resid), 1e-8)
            logdetK = 2.0*np.sum(np.log(np.diag(L))); logdetH = k*np.log(self.H)
            log_det_A = logdetK + logdetH
            return -0.5*log_det_A - ((self.nu+n)/2.0)*np.log(Q)
        else:
            # 로지스틱: 반드시 0/1 타깃(self.yb) 사용
            Xg = self.Xs[:, idx]
            beta = np.zeros(k)
            for _ in range(6): 
                z = Xg @ beta
                p = 1.0/(1.0+np.exp(-z))
                W = p*(1-p) + 1e-6
                K = (Xg.T * W) @ Xg + (1.0/self.H)*np.eye(k)
                try:
                    L = cholesky(K)
                except LinAlgError:
                    return -np.inf
                g = Xg.T @ (self.yb - p) - (1.0/self.H)*beta  # !!! 변경: yz→yb
                delta = solve(L.T, solve(L, g))
                beta = beta + delta
            z = Xg @ beta; p = 1.0/(1.0+np.exp(-z))
            eps = 1e-12
            loglik = np.sum(self.yb*np.log(p+eps) + (1-self.yb)*np.log(1-p+eps))
            logdetK = 2.0*np.sum(np.log(np.diag(L)))
            return loglik - 0.5*logdetK

    def _log_prior(self, gamma):
        k = int(np.sum(gamma)); p = len(gamma)
        pi = np.clip(self.prior_pi, 1e-8, 1-1e-8)
        return k*np.log(pi) + (p-k)*np.log(1.0-pi)

    def _log_post(self, gamma):
        lm = self._log_marginal(gamma)
        if not np.isfinite(lm): return -np.inf
        return lm + self._log_prior(gamma)

    def step(self, gamma):
        prop = self._cbs_proposal(gamma) if (self.rng.random()<self.phi) else self._ssvs_proposal(gamma)
        if np.sum(prop) > self.max_vars:
            return gamma, False
        lp_c = self._log_post(gamma); lp_p = self._log_post(prop)
        if np.log(self.rng.random()) < (lp_p - lp_c):
            return prop, True
        return gamma, False

    def run(self, n_iter=50000, burn=5000, thin=20, init_k=20):
        # 초기값: 중심화 타깃과의 상관 기준 상위 init_k
        idx0 = np.argsort(-np.abs(self.XsTy_center))[:init_k]
        g = np.zeros(self.m, dtype=int); g[idx0]=1
        samples=[]; acc=0; props=0
        for it in range(n_iter):
            props += 1
            g, ok = self.step(g); acc += int(ok)
            if it>=burn and ((it-burn)%thin==0):
                samples.append(g.copy())
            if (it+1)%5000==0:
                print(f"Iter {it+1:,}: acc_rate={acc/props:.3f}, |γ|={np.sum(g)}")
        acc_rate = acc/props if props>0 else 0.0
        return {"samples": samples, "accept_rate": acc_rate, "last_gamma": g}

    def inclusion_prob(self, samples):
        if not samples: return np.zeros(self.m)
        return np.mean(np.asarray(samples, int), axis=0)

    def selected_global_indices(self, mask):
        return self.screen_idx[np.where(mask==1)[0]]

# ---------------------------
# main: 단일 실행
# ---------------------------
def main():
    X = np.loadtxt("C:/Users/julie/Desktop/sam/data/X_lo.txt")
    y = np.loadtxt("C:/Users/julie/Desktop/sam/data/y_lo.txt")
    true_idx = np.loadtxt("C:/Users/julie/Desktop/sam/data/true_signal_indices_lo.txt", dtype=int) - 1  # 1-based → 0-based

    print(f"데이터 크기: X={X.shape}, y={y.shape}, 진짜 신호 개수={len(true_idx)}")

    model = HybridCBSFixed(
        X, y,
        screen_top=500,
        phi=0.9, cbs_phi=0.5,
        max_vars=150,
        prior_pi=0.03,     # ← 고정
        likelihood='logistic',
        H=1000.0, nu=3.0, lamb=1.0,
        random_state=123
    )


    res = model.run(
        n_iter=100000, burn=10000, thin=20, init_k=50
    )

    samples = res["samples"]
    inc = model.inclusion_prob(samples)
    tau = 0.2
    sel_mask = (inc >= tau).astype(int)
    sel_global = model.selected_global_indices(sel_mask)

    hit = len(set(sel_global) & set(true_idx))
    print("\n==== 결과 요약 ====")
    print(f"수용률: {res['accept_rate']:.3f}")
    print(f"선택 변수 개수: {len(sel_global)}")
    print(f"진짜 신호 맞춘 개수: {hit} / {len(true_idx)}")
    print("상위 20개 포함확률:")
    for j in np.argsort(-inc)[:20]:
        print(f"var {model.screen_idx[j]:5d}: {inc[j]:.3f}")

if __name__ == "__main__":
    main()
