# 파일명: hybrid_cbs_logit_final.py
import numpy as np
from numpy.linalg import cholesky, LinAlgError, solve
from scipy.special import expit


class HybridCBSLogitFinal:
    """
    최종 최적화 버전
    - Longer run + better mixing
    - Adaptive proposal
    - Temperature annealing (초기 exploration 강화)
    """

    def __init__(self, X, y,
                 random_state=123,
                 screen_top=1200,
                 phi=0.88,              # CBS 비율 약간 증가
                 max_vars=180,          # 더 여유있게
                 prior_pi=None,
                 H=1200.0,              # 약간 증가
                 y_add_prob=0.92        # y 기반 더 강화
                 ):
        rng = np.random.default_rng(random_state)
        self.rng = rng

        X = np.asarray(X, float)
        y = np.asarray(y, float)

        Xm = X.mean(axis=0, keepdims=True)
        Xs = X.std(axis=0, keepdims=True)
        Xs[Xs < 1e-12] = 1.0
        Xz = (X - Xm) / Xs

        if not np.all(np.isin(y, [0., 1.])):
            yb = (y > 0.5).astype(float)
        else:
            yb = y.copy()

        yc = yb - yb.mean()
        self.Xz_full = Xz
        self.yb = yb
        self.yc = yc
        self.n, self.p = Xz.shape

        # SIS
        scores = np.abs(Xz.T @ yc) / (self.n - 1.0)
        m = min(screen_top, self.p)
        sel = np.argsort(-scores)[:m]

        self.screen_idx = sel
        Xs = Xz[:, sel]
        self.Xs = Xs
        self.m = m

        self.Cs = (Xs.T @ Xs) / (self.n - 1.0)
        self.XsTy_center = Xs.T @ yc
        self.y_cor_abs = np.abs(self.XsTy_center) / np.sqrt(self.n - 1.0)

        self.max_vars = int(max_vars)
        self.phi = float(phi)
        self.H = float(H)
        self.y_add_prob = float(y_add_prob)

        if prior_pi is None:
            prior_pi = max(0.03, min(0.25, 55.0 / self.m))  # 약간 증가
        self.prior_pi = float(prior_pi)
        
        self._cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
        # 적응적 제안을 위한 카운터
        self.visit_count = np.zeros(self.m, dtype=int)
        
        print(f"초기화: n={self.n}, m={self.m}, H={self.H}, pi={self.prior_pi:.4f}")

    def _gamma_to_key(self, gamma):
        return tuple(np.where(gamma == 1)[0])

    def _cbs_proposal(self, gamma):
        """적응적 CBS - 방문 빈도 기반"""
        g = gamma.copy()
        I = np.where(g == 1)[0]
        E = np.where(g == 0)[0]
        k = len(I)

        target_k = 58

        if k == 0:
            move = "add"
        elif k < target_k:
            u = self.rng.random()
            move = "add" if u < 0.77 else ("swap" if u < 0.96 else "del")
        elif k > target_k:
            u = self.rng.random()
            move = "del" if u < 0.53 else ("swap" if u < 0.88 else "add")
        else:
            u = self.rng.random()
            move = "add" if u < 0.42 else ("del" if u < 0.72 else "swap")

        if move == "add":
            if len(E) == 0:
                return g
            if len(I) == 0:
                j = E[np.argmax(self.y_cor_abs[E])]
                g[j] = 1
                return g
            
            if self.rng.random() < self.y_add_prob:
                # y 상관 + 방문 빈도 역수 (덜 방문된 변수 우선)
                visit_penalty = 1.0 / (self.visit_count[E] + 1.0)
                weights = (self.y_cor_abs[E] ** 2) * visit_penalty
                weights = weights / weights.sum()
                j = self.rng.choice(E, p=weights)
                g[j] = 1
                return g
            
            base = self.rng.choice(I)
            c = np.abs(self.Cs[base, E])
            low_cor = np.argsort(c)[:max(1, len(E)//5)]
            j = E[self.rng.choice(low_cor)]
            g[j] = 1
            return g

        elif move == "del":
            if len(I) == 0:
                return g
            if len(I) == 1:
                g[I[0]] = 0
                return g
            
            # y 상관 낮은 것 + 많이 방문된 것 우선 제거
            visit_bonus = self.visit_count[I] + 1.0
            weights = visit_bonus / (self.y_cor_abs[I] + 0.01)
            weights = weights / weights.sum()
            j_del = self.rng.choice(I, p=weights)
            g[j_del] = 0
            return g

        else:  # swap
            if len(I) == 0 or len(E) == 0:
                return g
            
            if len(I) > 1:
                visit_bonus = self.visit_count[I] + 1.0
                weights = visit_bonus / (self.y_cor_abs[I] + 0.01)
                weights = weights / weights.sum()
                j_del = self.rng.choice(I, p=weights)
            else:
                j_del = I[0]
            g[j_del] = 0
            
            E_after = np.where(g == 0)[0]
            if len(E_after) == 0:
                return g
            
            visit_penalty = 1.0 / (self.visit_count[E_after] + 1.0)
            weights = (self.y_cor_abs[E_after] ** 2) * visit_penalty
            weights = weights / weights.sum()
            j_add = self.rng.choice(E_after, p=weights)
            g[j_add] = 1
            return g

    def _ssvs_proposal(self, gamma):
        g = gamma.copy()
        # 덜 방문된 변수 우선
        visit_penalty = 1.0 / (self.visit_count + 1.0)
        weights = (self.y_cor_abs ** 1.5) * visit_penalty
        weights = weights / weights.sum()
        j = self.rng.choice(len(g), p=weights)
        g[j] = 1 - g[j]
        return g

    def _log_marginal_logistic_fast(self, gamma):
        idx = np.where(gamma == 1)[0]
        k = len(idx)
        n = self.n

        if k == 0:
            p0 = np.clip(self.yb.mean(), 0.01, 0.99)
            return np.sum(self.yb * np.log(p0) + (1 - self.yb) * np.log(1 - p0))

        if k > min(n // 3, 130):
            return -np.inf

        Xg = self.Xs[:, idx]
        XTX = Xg.T @ Xg
        diag_XTX = np.diag(XTX)
        if np.any(diag_XTX < 1e-10):
            return -np.inf

        beta = np.zeros(k)
        max_iter = min(12, 6 + k // 10)
        
        for iter_nr in range(max_iter):
            z = Xg @ beta
            z = np.clip(z, -25, 25)
            p = expit(z)
            
            if np.any(~np.isfinite(p)):
                return -np.inf
            
            W = p * (1 - p)
            W = np.maximum(W, 1e-6)
            
            sqrt_W = np.sqrt(W)
            XW = Xg * sqrt_W[:, None]
            K = XW.T @ XW + (1.0 / self.H + 0.01) * np.eye(k)
            
            try:
                L = cholesky(K)
            except LinAlgError:
                return -np.inf

            grad = Xg.T @ (self.yb - p) - beta / self.H
            
            try:
                delta = solve(L.T, solve(L, grad))
            except:
                return -np.inf
            
            step = 1.0
            if np.max(np.abs(delta)) > 3.0:
                step = 3.0 / np.max(np.abs(delta))
            
            beta = beta + step * delta
            
            if np.max(np.abs(delta)) < 1e-4:
                break
            
            if np.max(np.abs(beta)) > 30:
                return -np.inf

        z = Xg @ beta
        z = np.clip(z, -25, 25)
        p = expit(z)
        
        eps = 1e-10
        loglik = np.sum(self.yb * np.log(p + eps) + (1 - self.yb) * np.log(1 - p + eps))

        if not np.isfinite(loglik):
            return -np.inf

        try:
            logdetK = 2.0 * np.sum(np.log(np.diag(L)))
        except:
            return -np.inf

        quad = (beta @ beta) / (2.0 * self.H)
        result = loglik - quad - 0.5 * logdetK + 0.5 * k * np.log(self.H)
        
        return result if np.isfinite(result) else -np.inf

    def _log_prior(self, gamma):
        k = int(np.sum(gamma))
        p = len(gamma)
        pi = np.clip(self.prior_pi, 1e-8, 1 - 1e-8)
        return k * np.log(pi) + (p - k) * np.log(1.0 - pi)

    def _log_post(self, gamma):
        key = self._gamma_to_key(gamma)
        if key in self._cache:
            self._cache_hits += 1
            return self._cache[key]
        
        self._cache_misses += 1
        
        lm = self._log_marginal_logistic_fast(gamma)
        if not np.isfinite(lm):
            result = -np.inf
        else:
            result = lm + self._log_prior(gamma)
        
        if len(self._cache) > 8000:
            keys = list(self._cache.keys())
            for k in keys[:len(keys)//2]:
                del self._cache[k]
        
        self._cache[key] = result
        return result

    def step(self, gamma, temperature=1.0):
        """Temperature annealing for better exploration"""
        if self.rng.random() < self.phi:
            prop = self._cbs_proposal(gamma)
        else:
            prop = self._ssvs_proposal(gamma)

        k_prop = np.sum(prop)
        if k_prop > self.max_vars or k_prop == 0:
            return gamma, False

        lp_c = self._log_post(gamma)
        lp_p = self._log_post(prop)

        if not np.isfinite(lp_c) or not np.isfinite(lp_p):
            return gamma, False

        # Temperature annealing: 초반 더 탐색적
        if np.log(self.rng.random()) < (lp_p - lp_c) / temperature:
            # 방문 카운트 업데이트
            idx_prop = np.where(prop == 1)[0]
            self.visit_count[idx_prop] += 1
            return prop, True
        
        # 현재 상태도 카운트
        idx_curr = np.where(gamma == 1)[0]
        self.visit_count[idx_curr] += 1
        return gamma, False

    def run(self, n_iter=200000, burn=25000, thin=35, init_k=28):
        """더 긴 run으로 수렴성 향상"""
        idx0 = np.argsort(-self.y_cor_abs)[:init_k]
        g = np.zeros(self.m, dtype=int)
        g[idx0] = 1

        print(f"초기: |gamma|={np.sum(g)}\n")
        
        samples = []
        acc = 0
        props = 0

        print(f"MCMC 시작: {n_iter:,} iterations\n")
        
        for it in range(n_iter):
            # Temperature annealing: 처음 10%는 탐색 강화
            if it < n_iter // 10:
                temp = 1.0 + 0.5 * (1.0 - it / (n_iter // 10))
            else:
                temp = 1.0
            
            props += 1
            g, ok = self.step(g, temperature=temp)
            acc += int(ok)

            if it >= burn and ((it - burn) % thin == 0):
                samples.append(g.copy())

            if (it + 1) % 10000 == 0:
                cache_rate = self._cache_hits / (self._cache_hits + self._cache_misses) if (self._cache_hits + self._cache_misses) > 0 else 0
                print(f"Iter {it+1:6,}: acc={acc/props:.3f}, |γ|={np.sum(g):3d}, "
                      f"samples={len(samples):4d}, cache={cache_rate:.2f}, temp={temp:.2f}")

        acc_rate = acc / props if props > 0 else 0.0
        print(f"\n완료: {len(samples)} samples collected")
        return {"samples": samples, "accept_rate": acc_rate, "last_gamma": g}

    @staticmethod
    def inclusion_prob(samples):
        if not samples:
            return np.array([])
        arr = np.asarray(samples, int)
        return arr.mean(axis=0)

    def selected_global_indices(self, mask):
        return self.screen_idx[np.where(mask == 1)[0]]


def main():
    import time
    
    print("=" * 70)
    print("Final Hybrid-CBS for Logistic Regression")
    print("=" * 70)
    
    t0 = time.time()
    
    X = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\X_lo.txt")
    y = np.loadtxt(r"C:\Users\julie\Desktop\sam\data\y_lo.txt")
    
    try:
        true_idx = np.loadtxt(
            r"C:\Users\julie\Desktop\sam\data\true_signal_indices_lo.txt",
            dtype=int
        ) - 1
    except:
        print("Warning: true_idx 파일 없음")
        true_idx = np.array([])

    print(f"데이터: X={X.shape}, y={y.shape}")
    print(f"y 분포: 0={np.sum(y==0)}, 1={np.sum(y==1)}")
    
    model = HybridCBSLogitFinal(
        X, y,
        random_state=123,
        screen_top=1200,
        phi=0.9,
        max_vars=180,
        prior_pi=None,
        H=1200.0,
        y_add_prob=0.92
    )

    if len(true_idx) > 0:
        sel = model.screen_idx
        true_in_sis = np.intersect1d(sel, true_idx)
        print(f"SIS에서 살아남은 true 변수 수: {len(true_in_sis)} / {len(true_idx)}")
    
    print("=" * 70)

    res = model.run(
        n_iter=200000,     # 2배 증가
        burn=25000,        # burn-in 증가
        thin=35,           # thin 증가로 독립성 향상
        init_k=28
    )

    samples = res["samples"]
    
    if len(samples) == 0:
        print("\n오류: 샘플 수집 실패")
        return
    
    inc = model.inclusion_prob(samples)

    print("\n" + "=" * 70)
    print("결과 분석")
    print("=" * 70)

    # Top-k 분석
    print("\n[Top-k 분석]")
    for top_k in [40, 50, 60, 70, 90, 110]:
        idx_sorted = np.argsort(-inc)
        top_local = idx_sorted[:top_k]
        sel_global_top = model.screen_idx[top_local]

        if len(true_idx) > 0:
            hit_top = len(set(sel_global_top) & set(true_idx))
            recall = hit_top / len(true_idx) * 100
            precision = hit_top / len(sel_global_top) * 100
            print(f"Top-{top_k:3d}: {hit_top:2d}/{len(true_idx)} hits "
                  f"(Recall={recall:5.1f}%, Precision={precision:5.1f}%)")

    # Threshold 분석
    print("\n[Threshold 분석]")
    for tau in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        sel_mask = (inc >= tau).astype(int)
        sel_global = model.selected_global_indices(sel_mask)

        if len(true_idx) > 0:
            hit = len(set(sel_global) & set(true_idx))
            if len(sel_global) > 0:
                precision = hit / len(sel_global) * 100
            else:
                precision = 0.0
            recall = hit / len(true_idx) * 100
            print(f"τ={tau:.2f}: {len(sel_global):3d} vars, {hit:2d}/{len(true_idx)} hits "
                  f"(Recall={recall:5.1f}%, Precision={precision:5.1f}%)")

    print(f"\n수용률: {res['accept_rate']:.3f}")
    print(f"실행시간: {time.time()-t0:.1f}초")
    
    # PIP 분포 분석
    print(f"\nPIP 분포:")
    print(f"  PIP >= 0.5: {np.sum(inc >= 0.5)} vars")
    print(f"  PIP >= 0.3: {np.sum(inc >= 0.3)} vars")
    print(f"  PIP >= 0.2: {np.sum(inc >= 0.2)} vars")
    print(f"  Max PIP: {inc.max():.4f}")
    
    print("\n상위 50개 변수:")
    print("Rank  VarIdx   PIP    True?")
    print("-" * 35)
    top = np.argsort(-inc)[:50]
    for rank, j in enumerate(top, 1):
        is_true = "✓" if len(true_idx) > 0 and model.screen_idx[j] in true_idx else ""
        print(f"{rank:3d}.  {model.screen_idx[j]:5d}  {inc[j]:.4f}  {is_true:2s}")
    
    # FSR, NSR, r_cv 계산 
    tau = 0.20  # 원하는 threshold로 변경 가능
    sel_mask = (inc >= tau).astype(int)

    # 선택된 변수 (local index)
    selected_local = np.where(sel_mask == 1)[0]

    # 선택된 변수 (global index)
    selected_global = model.selected_global_indices(sel_mask)

    # 선택된 변수 중 진짜 변수
    selected_true = np.intersect1d(selected_global, true_idx)

    # 지표 계산
    num_selected = len(selected_global)
    num_true = len(true_idx)
    num_selected_true = len(selected_true)

    false_selected = num_selected - num_selected_true
    missed_true = num_true - num_selected_true

    # FSR, NSR, r_cv
    FSR = false_selected / num_selected if num_selected > 0 else 0.0
    NSR = missed_true / num_true if num_true > 0 else 0.0
    r_cv = num_selected_true / num_true if num_true > 0 else 0.0

    print("\n===============================")
    print("추가 지표 분석")
    print("===============================")
    print(f"Threshold τ = {tau}")
    print(f"선택된 변수 수: {num_selected}")
    print(f"선택된 변수(global): {selected_global}")
    print(f"선택된 변수 중 정답: {selected_true.tolist()}")
    print(f"FSR (False Selection Rate): {FSR:.4f}")
    print(f"NSR (Negative Selection Rate): {NSR:.4f}")
    print(f"r_cv (Recovery Rate): {r_cv:.4f}")
    print("===============================")
    
    # MAP 모델 계산 (posterior 기반)
    print("\n[MAP 기반 분석]")

    # 모든 샘플의 posterior 계산
    log_posts = []
    for g in samples:
        log_posts.append(model._log_post(g))

    log_posts = np.array(log_posts)

    # MAP γ = posterior 최대인 γ
    idx_map = np.argmax(log_posts)
    gamma_map = samples[idx_map]

    # MAP 선택 변수(local index)
    map_local = np.where(gamma_map == 1)[0]

    # global index 변환
    map_global = model.screen_idx[map_local]

    # true hits
    map_true = np.intersect1d(map_global, true_idx)

    num_selected = len(map_global)
    num_true = len(true_idx)
    num_selected_true = len(map_true)

    FSR = (num_selected - num_selected_true) / num_selected if num_selected > 0 else 0.0
    NSR = (num_true - num_selected_true) / num_true if num_true > 0 else 0.0
    Recovery = num_selected_true / num_true if num_true > 0 else 0.0

    print(f"MAP posterior index = {idx_map}")
    print(f"선택된 변수 수: {num_selected}")
    print(f"선택된 변수(global): {map_global}")
    print(f"선택된 true 변수 수: {num_selected_true}/{num_true}")
    print(f"선택된 true 변수: {map_true.tolist()}")
    print(f"FSR: {FSR:.4f}")
    print(f"NSR: {NSR:.4f}")
    print(f"Recovery: {Recovery:.4f}")
    print("===============================")




if __name__ == "__main__":
    main()