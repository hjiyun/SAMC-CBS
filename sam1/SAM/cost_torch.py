import torch, math, numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_DataX_t=_DataY_t=_DataNum=_lam=_aa=_bb=_vn=_DataP_total=None
_G=_g=_yty=None

def set_torch_context(x_np, y_np, data_num, lam, aa, bb, vnn):
    global _DataX_t,_DataY_t,_DataNum,_lam,_aa,_bb,_vn,_DataP_total,_G,_g,_yty
    _DataX_t = torch.tensor(x_np, dtype=torch.float64, device=device)
    _DataY_t = torch.tensor(y_np, dtype=torch.float64, device=device)
    _DataNum = int(data_num)
    _lam = float(lam)
    _aa  = float(aa)
    _bb  = float(bb)
    # ★ vn은 (0,1)로 강제 클램프
    _vn  = float(min(max(vnn, 1e-6), 1-1e-6))
    _DataP_total = _DataX_t.shape[1] + 1  # +intercept

    # Gram 캐시
    _G   = _DataX_t.T @ _DataX_t
    _g   = _DataX_t.T @ _DataY_t
    _yty = (_DataY_t * _DataY_t).sum()

def matrix_inverse_torch(A):
    try:
        inv_A = torch.linalg.inv(A)
        sign, logdet = torch.linalg.slogdet(A)
        return inv_A, logdet
    except RuntimeError:
        return None, float('inf')

def matrix_logdet_torch(A):
    try:    
        sign, logdet = torch.linalg.slogdet(A)
        return logdet
    except:
        return float('inf')
    

@torch.no_grad()
def compute_cost_torch(x_np):
    # x_np: 길이 = p+1 (intercept 포함), {0,1}
    if _DataX_t is None:
        raise RuntimeError("set_torch_context()를 먼저 호출하세요.")
    x_np = np.asarray(x_np, dtype=int).ravel()
    if x_np.size != _DataP_total:
        return 1e30  # 길이 불일치도 inf 대신 큰 값

    # mask (intercept 제외)
    m = torch.tensor(x_np[1:] == 1, dtype=torch.bool, device=device)
    dim = int(m.sum().item())
    # ★ 공집합이면 inf 말고 큰 유한값 반환
    if dim == 0:
        return 1e12

    # 부분 인덱싱
    idx  = torch.nonzero(m, as_tuple=False).squeeze(1)
    Gss  = _G.index_select(0, idx).index_select(1, idx)  # (dim,dim)
    temp = _g.index_select(0, idx)                       # (dim,)

    N   = float(_DataNum)
    lam = float(_lam)
    aa  = float(_aa)
    bb  = float(_bb)
    vn  = float(_vn)
    Ptot= int(_DataP_total)

    # A, B 구성 + 안정화용 지터
    A = Gss.clone()
    B = Gss.clone()
    diag = torch.arange(dim, device=device)
    A[diag, diag] += lam / (N + 1.0)
    B[diag, diag] += lam

    # ★ 치올레스키 재시도(지터 점증)
    def chol_logdet_z(Amat):
        jitter = 0.0
        for k in range(4):           # 최대 4번
            try:
                L = torch.linalg.cholesky(Amat)
                ld = 2.0 * torch.log(torch.diag(L)).sum()
                return L, ld, jitter
            except RuntimeError:
                jitter = (1e-9 if k==0 else jitter*10.0)
                Amat = Amat.clone()
                Amat[diag, diag] += jitter
        # 마지막엔 slogdet
        s, ld = torch.linalg.slogdet(Amat)
        if s <= 0:
            return None, float('inf'), jitter
        return None, ld, jitter

    LA, logdet1, _ = chol_logdet_z(A)
    if not torch.isfinite(logdet1):
        return 1e12   # inf 회피

    if LA is not None:
        z = torch.cholesky_solve(temp.unsqueeze(1), LA).squeeze(1)
    else:
        z = torch.linalg.solve(A, temp)

    LB, logdet2, _ = chol_logdet_z(B)
    if not torch.isfinite(logdet2):
        return 1e12

    # sigma2
    quad   = (z * temp).sum()
    sigma2 = _yty - (N / (N + 1.0)) * quad
    # ★ 음/0 방지
    sigma2 = torch.clamp(sigma2, min=torch.tensor(1e-12, dtype=torch.float64, device=device))

    # nlogp (모두 유한이 되게 clamp)
    s2_term = torch.clamp(sigma2 + 2.0 * bb, min=torch.tensor(1e-12, dtype=torch.float64, device=device))
    n_term  = max(1.0 + N, 1e-12)

    nlogp = ((N * 0.5 + aa) * torch.log(s2_term)
             + (dim * 0.5) * math.log(n_term)
             + 0.5 * (logdet1 - logdet2))

    # vn 로그도 안전하게
    nlogp = nlogp - dim * math.log(vn) - (Ptot - dim) * math.log(1.0 - vn)

    # 최종 보정: 혹시라도 비정상 값이면 큰 유한값
    val = float(nlogp) if math.isfinite(float(nlogp)) else 1e12
    return val

# 라우터가 이 함수를 바꿔 끼웁니다.
cost = compute_cost_torch