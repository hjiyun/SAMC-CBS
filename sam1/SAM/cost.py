import numpy as np
import scipy.linalg as la

# Global variables (will be set by main module)
DataP = 0
DataNum = 0
DataX = None
DataY = None
lambda_param = 0.01
a = 1
b = 1
vn = 0

def matrix_inverse(A):
    """Matrix inverse with log determinant calculation"""
    try:
        inv_A = np.linalg.inv(A)
        sign, logdet = np.linalg.slogdet(A)
        return inv_A, logdet
    except np.linalg.LinAlgError:
        return None, float('inf')

def matrix_logdet(A):
    """Calculate log determinant of matrix"""
    try:
        sign, logdet = np.linalg.slogdet(A)
        return logdet
    except:
        return float('inf')

def cpucost(x):
    """
    Calculate cost function (negative log posterior)
    
    This is the main cost function from cost.c
    
    Parameters:
    x: binary array indicating selected variables (1-indexed in original)
    
    Returns:
    cost value (negative log posterior)
    """
    global DataP, DataNum, DataX, DataY, lambda_param, a, b, vn
    
    # Calculate dimension (number of selected variables)
    dim = 0
    for i in range(DataP):
        dim += x[i]
    
    if dim == 0:
        return float('inf')
    
    # Create data matrix for selected variables
    datax = np.zeros((DataNum, dim))
    k = 0
    for j in range(DataP):
        if x[j] == 1:
            for i in range(DataNum):
                datax[i, k] = DataX[i, j]
            k += 1
    
    # Initialize matrices A and B
    A = np.zeros((dim, dim))
    B = np.zeros((dim, dim))
    
    # Calculate A and B matrices
    for i in range(dim):
        for j in range(i + 1):
            A[i, j] = 0.0
            for k in range(DataNum):
                A[i, j] += datax[k, i] * datax[k, j]
            B[i, j] = A[i, j]
            
            if i == j:
                A[i, i] += lambda_param / (DataNum + 1)
                B[i, i] += lambda_param
            else:
                A[j, i] = A[i, j]
                B[j, i] = A[i, j]
    
    # Calculate matrix inverse and log determinant
    IA, logdet1 = matrix_inverse(A)
    if IA is None:
        return float('inf')
    
    logdet2 = matrix_logdet(B)
    if logdet2 == float('inf'):
        return float('inf')
    
    # Calculate temp vectors
    temp = np.zeros(dim)
    temp2 = np.zeros(dim)
    
    for i in range(dim):
        temp[i] = 0
        for j in range(DataNum):
            temp[i] += DataY[j] * datax[j, i]
    
    for i in range(dim):
        temp2[i] = 0
        for j in range(dim):
            temp2[i] += temp[j] * IA[j, i]
    
    # Calculate sigma2
    sigma2 = 0.0
    for i in range(DataNum):
        sigma2 += DataY[i] * DataY[i]
    
    for i in range(dim):
        sigma2 -= (DataNum / (DataNum + 1.0)) * temp2[i] * temp[i]
    
    # Calculate negative log posterior
    nlogp = ((DataNum * 1.0 / 2 + a) * np.log(sigma2 + 2.0 * b) + 
             dim * 1.0 / 2 * np.log(1.0 + DataNum) + 
             0.5 * (logdet1 - logdet2))
    
    return nlogp - dim * np.log(vn) - (DataP - dim) * np.log(1.0 - vn)

# ---------------------------------------------------------------------------
# Gram 행렬 캐시를 쓰는 빠른 구현
#
# cpucost()와 수식은 같다 (cost.c 의 cost()). 차이는 X'X, X'y, y'y 를 한 번만
# 계산해 두고 부분행렬만 꺼내 쓴다는 점이다.
#
# 캐시는 "지금 모듈에 걸려 있는 DataX / DataY 객체"에 묶인다. 다른 배열이
# 대입되면 자동으로 다시 계산한다. C 원본에서 cost()는 항상 현재의 전역 DataX를
# 읽으므로(samc()가 열을 정렬한 뒤에는 정렬된 DataX), 여기서도 캐시가 현재
# DataX와 어긋나지 않게 하는 것이 핵심이다.
# 같은 배열을 제자리에서(in place) 고친 경우에는 invalidate_cache()를 불러야 한다.
# ---------------------------------------------------------------------------
_cache = {"X": None, "y": None, "G": None, "g": None, "yty": 0.0}


def invalidate_cache():
    """DataX / DataY 를 제자리에서 수정한 뒤 호출한다."""
    _cache["X"] = None
    _cache["y"] = None


def _gram():
    if _cache["X"] is not DataX or _cache["y"] is not DataY:
        X = np.asarray(DataX, dtype=float)
        y = np.asarray(DataY, dtype=float)
        _cache["G"] = X.T @ X
        _cache["g"] = X.T @ y
        _cache["yty"] = float(y @ y)
        _cache["X"] = DataX
        _cache["y"] = DataY
    return _cache["G"], _cache["g"], _cache["yty"]


def fastcost(x):
    """cpucost()와 같은 값을 돌려주는 빠른 구현 (음의 로그 사후확률)."""
    idx = np.flatnonzero(np.asarray(x))
    dim = idx.size
    if dim == 0:
        return float('inf')

    G, g, yty = _gram()

    A = G[np.ix_(idx, idx)].copy()
    B = A.copy()
    d = np.arange(dim)
    A[d, d] += lambda_param / (DataNum + 1)
    B[d, d] += lambda_param

    temp = g[idx]
    try:
        temp2 = np.linalg.solve(A, temp)          # IA * X'y
    except np.linalg.LinAlgError:
        return float('inf')
    # C 원본은 LU 분해 대각원소의 log|.| 합을 쓴다 → log|det|
    logdet1 = np.linalg.slogdet(A)[1]
    logdet2 = np.linalg.slogdet(B)[1]
    if not (np.isfinite(logdet1) and np.isfinite(logdet2)):
        return float('inf')

    sigma2 = yty - (DataNum / (DataNum + 1.0)) * float(temp @ temp2)

    nlogp = ((DataNum * 1.0 / 2 + a) * np.log(sigma2 + 2.0 * b) +
             dim * 1.0 / 2 * np.log(1.0 + DataNum) +
             0.5 * (logdet1 - logdet2))

    return float(nlogp - dim * np.log(vn) - (DataP - dim) * np.log(1.0 - vn))


# 기본 구현. metmove2 / metropini2 / samcfunction 은 cost.cost(...) 를 부른다.
cost = fastcost


def set_backend(name):
    """'fast' (기본, Gram 캐시) 또는 'python' (cost.c 를 그대로 옮긴 cpucost)."""
    global cost
    if name in ("python", "cpu", "reference"):
        cost = cpucost
    elif name == "fast":
        cost = fastcost
    else:
        raise ValueError(f"unknown cost backend: {name}")