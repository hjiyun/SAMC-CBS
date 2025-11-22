import numpy as np

DataP = 0
DataNum = 0
DataX = None
DataY = None
lambda_param = 100.0    # 0.01 → 100.0 (로지스틱용 prior 분산)
a = 1
b = 1
vn = 0

def cost(x):
    """
    Logistic regression cost function (더 안정화된 버전)
    """
    global DataP, DataNum, DataX, DataY, lambda_param, a, b, vn
    
    dim = 0
    for i in range(DataP):
        dim += x[i]
    
    if dim == 0:
        return float('inf')
    
    # 🔥 너무 큰 모델 즉시 reject 🔥
    if dim > min(DataNum // 3, 80):
        return float('inf')
    
    # Create data matrix
    datax = np.zeros((DataNum, dim))
    k = 0
    for j in range(DataP):
        if x[j] == 1:
            for i in range(DataNum):
                datax[i, k] = DataX[i, j]
            k += 1
    
    # 🔥 다중공선성 체크 🔥
    try:
        XTX = datax.T @ datax
        cond = np.linalg.cond(XTX)
        if cond > 1e12:
            return float('inf')
    except:
        return float('inf')
    
    beta = np.zeros(dim)
    
    # 🔥 Newton-Raphson with better convergence 🔥
    max_iter = 20
    prev_loglik = -1e100
    
    for iter_nr in range(max_iter):
        z = datax @ beta
        z = np.clip(z, -20, 20)  # 더 보수적인 clipping
        
        # Sigmoid with stability
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-8, 1 - 1e-8)
        
        # Log-likelihood
        loglik = np.sum(DataY * np.log(p) + (1 - DataY) * np.log(1 - p))
        
        # 🔥 발산 체크 🔥
        if not np.isfinite(loglik):
            return float('inf')
        
        # 🔥 수렴 체크 🔥
        if iter_nr > 0 and abs(loglik - prev_loglik) < 1e-6:
            break
        
        # 🔥 감소 체크 (gradient descent 실패) 🔥
        if iter_nr > 0 and loglik < prev_loglik - 1.0:
            return float('inf')
        
        prev_loglik = loglik
        
        # Weights
        W = p * (1 - p)
        W = np.maximum(W, 1e-7)
        
        # Hessian with ridge
        sqrt_W = np.sqrt(W)
        XW = datax * sqrt_W[:, None]
        H = XW.T @ XW + (1.0 / lambda_param + 0.05) * np.eye(dim)  # ridge 증가
        
        try:
            L = np.linalg.cholesky(H)
        except:
            return float('inf')
        
        # Gradient
        grad = datax.T @ (DataY - p) - beta / lambda_param
        
        try:
            delta = np.linalg.solve(L.T, np.linalg.solve(L, grad))
        except:
            return float('inf')
        
        # 🔥 Step size control (더 보수적) 🔥
        step = 1.0
        max_delta = np.max(np.abs(delta))
        if max_delta > 2.0:
            step = 2.0 / max_delta
        
        beta = beta + step * delta
        
        # 🔥 Beta 범위 체크 🔥
        if np.max(np.abs(beta)) > 20:
            return float('inf')
    
    # Final evaluation
    z = datax @ beta
    z = np.clip(z, -20, 20)
    p = 1.0 / (1.0 + np.exp(-z))
    p = np.clip(p, 1e-8, 1 - 1e-8)
    
    loglik = np.sum(DataY * np.log(p) + (1 - DataY) * np.log(1 - p))
    
    if not np.isfinite(loglik):
        return float('inf')
    
    # Laplace correction with stability
    try:
        sign, logdetH = np.linalg.slogdet(H)
        if sign <= 0:
            return float('inf')
    except:
        return float('inf')
    
    quad = (beta @ beta) / (2.0 * lambda_param)
    
    # Negative log posterior
    nlogp = -loglik + quad + 0.5 * logdetH - 0.5 * dim * np.log(lambda_param)
    
    # Add prior on model size
    nlogp = nlogp - dim * np.log(vn) - (DataP - dim) * np.log(1.0 - vn)
    
    if not np.isfinite(nlogp) or nlogp > 1e10:
        return float('inf')
    
    return nlogp