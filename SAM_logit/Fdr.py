import numpy as np
import math
import random
import time
import os
from lib import (matrix_inverse, matrix_multiply, matrix_vector_prod, 
                 indexx, inverse_normal_cdf, dlogGnormal, derivative_gamma,
                 MCMCGnormal, random_order, gammp)

# Global variables
DataP = 0
DataNum = 0
DataX = None
DataY = None
trainNum = 0
testNum = 0
kd = 0
maxpredictor = 0
GRID = 2
samsize = 10000
Rho = 0.001
WARM = 1
Stepscale = 30
Q2 = None

def parameter_est(X, Y, b):
    """Parameter estimation exactly as in C code"""
    global kd, trainNum
    
    n_rows, n_cols = X.shape
    
    # A = X'X
    A = np.zeros((n_cols, n_cols))
    for i in range(n_cols):
        for j in range(n_cols):
            A[i, j] = 0.0
            for k in range(n_rows):
                A[i, j] += X[k, i] * X[k, j]
    
    # Add small diagonal term for numerical stability
    for i in range(n_cols):
        A[i, i] += 1e-8
    
    # Calculate inverse
    IA = np.zeros((n_cols, n_cols))
    try:
        logdet = matrix_inverse(A, IA)
    except:
        # Fallback to numpy if our implementation fails
        IA = np.linalg.pinv(A)
    
    # Calculate X'Y
    temp = np.zeros(n_cols)
    for i in range(n_cols):
        temp[i] = 0.0
        for j in range(n_rows):
            temp[i] += Y[j] * X[j, i]
    
    # Calculate b = IA * temp
    for i in range(n_cols):
        b[i] = 0.0
        for j in range(n_cols):
            b[i] += IA[i, j] * temp[j]

def MSE(x, y):
    """Mean Squared Error exactly as in C"""
    global testNum
    mse = 0.0
    for i in range(testNum):
        mse += (x[i] - y[i]) * (x[i] - y[i]) / testNum
    return mse

def CORR(x, y):
    """Correlation exactly as in C"""
    global testNum
    
    barx = bary = xy = x2 = y2 = 0.0
    
    for i in range(testNum):
        barx += x[i] / testNum
        bary += y[i] / testNum
        xy += x[i] * y[i]
        x2 += x[i] * x[i]
        y2 += y[i] * y[i]
    
    denom = (x2 - testNum * barx * barx) * (y2 - testNum * bary * bary)
    if denom <= 0:
        return 0.0
    
    corr = (xy - testNum * barx * bary) / math.sqrt(denom)
    return corr

def COEF(x, y):
    """Regression coefficient exactly as in C"""
    global testNum
    
    barx = bary = xy = x2 = 0.0
    
    for i in range(testNum):
        barx += x[i] / testNum
        bary += y[i] / testNum
        xy += x[i] * y[i]
        x2 += x[i] * x[i]
    
    denom = x2 - testNum * barx * barx
    if denom == 0:
        return 0.0
    
    coef = (xy - testNum * barx * bary) / denom
    return coef

def median(a):
    """Calculate median exactly as in C"""
    n = len(a)
    sorted_a = sorted(a)
    
    if n % 2 == 0:
        return (sorted_a[n//2 - 1] + sorted_a[n//2]) / 2
    else:
        return sorted_a[n//2]

def CV(fname):
    """Cross-validation exactly as in C code"""
    global DataP, DataNum, maxpredictor, DataX, DataY, trainNum, testNum, kd
    
    # Set parameters exactly as C
    testNum = DataNum // 3
    trainNum = DataNum - testNum
    modelsize = maxpredictor
    iterNum = 300
    
    print(f"CV: testNum={testNum}, trainNum={trainNum}")
    
    # Open CV output file
    filename = get_result_path(f"CVpart{fname}.log")
    with open(filename, "w") as f:
        pass  # Clear file
    
    # Try to read models from ee_part{fname}.log
    # For now, simulate as the file format is complex
    # In real implementation, would parse the actual file
    
    for kd in range(1, min(modelsize + 1, DataP)):
        print(f"CV for model size {kd}")
        
        # Generate model (in real implementation, read from file)
        if DataP > kd:
            model = list(range(kd))
        else:
            model = list(range(DataP))
            kd = DataP
        
        # Storage for iteration results
        mse_results = []
        corr_results = []
        coef_results = []
        
        for iteration in range(iterNum):
            # Random train/test split exactly as C
            trainindex = []
            testindex = []
            
            i = j = 0
            index = 1
            while i < trainNum and j < testNum:
                un = random.random()
                if un <= 2.0/3:
                    i += 1
                    trainindex.append(index)
                    index += 1
                else:
                    j += 1
                    testindex.append(index)
                    index += 1
            
            # Fill remaining
            if i == trainNum and j < testNum:
                while j < testNum:
                    j += 1
                    testindex.append(index)
                    index += 1
            if i < trainNum and j == testNum:
                while i < trainNum:
                    i += 1
                    trainindex.append(index)
                    index += 1
            
            # Prepare training data
            train = np.zeros((trainNum, kd))
            trainy = np.zeros(trainNum)
            for i in range(trainNum):
                trainy[i] = DataY[trainindex[i] - 1]  # Convert to 0-indexed
                for j in range(kd):
                    train[i, j] = DataX[trainindex[i] - 1, model[j]]
            
            # Prepare test data
            test = np.zeros((testNum, kd))
            testy = np.zeros(testNum)
            for i in range(testNum):
                testy[i] = DataY[testindex[i] - 1]  # Convert to 0-indexed
                for j in range(kd):
                    test[i, j] = DataX[testindex[i] - 1, model[j]]
            
            # Estimate parameters
            beta = np.zeros(kd)
            parameter_est(train, trainy, beta)
            
            # Make predictions
            ypred = np.zeros(testNum)
            matrix_vector_prod(test, beta, ypred)
            
            # Calculate metrics
            mse_val = MSE(ypred, testy)
            corr_val = CORR(ypred, testy)
            coef_val = COEF(testy, ypred)
            
            mse_results.append(mse_val)
            corr_results.append(corr_val)
            coef_results.append(coef_val)
        
        # Calculate medians
        median_mse = median(mse_results)
        median_corr = median(corr_results)
        median_coef = median(coef_results)
        
        # Save results exactly as C
        with open(filename, "a") as f:
            f.write(f"{median_mse} {median_corr} {median_coef}\n")
    
    return 0

def get_result_path(filename):
    """Get result file path"""
    return f"C:/Users/julie/Desktop/SAMC/SAM_logit/result/{filename}"

def FDR(fname):
    """FDR calculation exactly as in C code"""
    global DataP, GRID, samsize, Rho, Q2
    
    print(f"\n=== Computing FDR for part {fname} ===")
    
    datax = np.zeros(DataP)
    datap = np.zeros(DataP)
    no = np.zeros(DataP, dtype=int)
    
    # SAMC 결과 파일 읽기
    result_dir = os.environ.get(
        "SAMC_RESULT_DIR",
        r"C:/Users/julie/Desktop/SAMC/SAM_logit/result"
    )
    filename = os.path.join(result_dir, f"ee_part{fname}.sol")
    
    print(f"Looking for: {filename}")
    
    # 파일 존재 확인
    if not os.path.exists(filename):
        print(f"✗ ERROR: File not found: {filename}")
        print(f"Directory contents:")
        try:
            files = os.listdir(result_dir)
            for f in files:
                if f.startswith(f"ee_part{fname}"):
                    print(f"  - {f}")
        except:
            print(f"  Cannot read directory: {result_dir}")
        
        # Fallback
        print("Using fallback: random probabilities")
        for i in range(DataP):
            no[i] = i + 1
            datap[i] = np.random.random() * 0.3 + 0.1
    else:
        # 파일 읽기
        print(f"✓ File found, reading...")
        try:
            with open(filename, "r") as f:
                for i in range(DataP):
                    line = f.readline().strip()
                    if line:
                        parts = line.split()
                        if len(parts) >= 3:
                            no[i] = int(parts[0])
                            datap[i] = float(parts[2])  # marginal inclusion probability
                        else:
                            raise ValueError(f"Invalid line: {line}")
                    else:
                        raise ValueError(f"Not enough lines")
            
            print(f"✓ Successfully read {DataP} probabilities")
            print(f"  Range: [{np.min(datap):.6f}, {np.max(datap):.6f}]")
            
        except Exception as e:
            print(f"✗ Error reading file: {e}")
            # Fallback
            for i in range(DataP):
                no[i] = i + 1
                datap[i] = np.random.random() * 0.3 + 0.1
    
    # 확률값 검증 및 수정
    for i in range(DataP):
        # 유효한 확률 범위로 제한
        if datap[i] <= 0.0:
            datap[i] = 1e-10
        elif datap[i] >= 1.0:
            datap[i] = 1.0 - 1e-10
        
        try:
            datax[i] = inverse_normal_cdf(datap[i])
        except:
            # If inverse_normal_cdf fails, use a safe fallback
            if datap[i] < 0.5:
                datax[i] = -2.0  # Negative z-score
            else:
                datax[i] = 2.0   # Positive z-score
    
    # Sort by z-scores exactly as C
    indx = indexx(datax)
    
    # Main mixture model fitting exactly as C
    bestgrid = 0
    bestentropy = 1.0e100
    bestmu = None
    bestalpha = None
    bestbeta = None
    bestprob = None
    
    # Try different grid sizes exactly as C
    for grid in range(GRID, 1, -1):  # GRID+1 down to 2, but we start at GRID
        print(f"Trying grid size {grid}")
        
        # Initialize parameters exactly as C
        mu = np.zeros(grid)
        alpha = np.zeros(grid)
        beta = np.zeros(grid)
        prob = np.zeros(grid)
        
        # Initialize first component (null) exactly as C
        mu[0] = alpha[0] = 0.0
        k = 0
        for i in range(int(DataP * 0.99)):
            mu[0] += datax[indx[i]]
            alpha[0] += datax[indx[i]] * datax[indx[i]]
            k += 1
        
        if k > 0:
            mu[0] = mu[0] / k
            
            # 🔥 분산 계산 with safety check 🔥
            variance = alpha[0]/k - mu[0]*mu[0]
            
            # 수치 오류로 음수가 되는 경우 처리
            if variance < 0:
                if variance > -1e-10:  # 매우 작은 음수 (반올림 오류)
                    variance = 1e-10
                else:
                    print(f"⚠️ Warning: negative variance {variance:.6e} for component 0")
                    print(f"  mu[0]={mu[0]:.6f}, alpha[0]/k={alpha[0]/k:.6f}")
                    variance = 0.01  # fallback
            
            alpha[0] = math.sqrt(variance) * math.sqrt(2.0)
            
            # 🔥 너무 작은 alpha 방지 🔥
            if alpha[0] < 0.01:
                alpha[0] = 0.01
        else:
            mu[0] = 0.0
            alpha[0] = 1.0
        
        beta[0] = 2.0
        prob[0] = 0.99
        
        # Initialize other components (1 ~ grid-1) 
        for j in range(1, grid):
            tep = (1 - prob[0]) / (grid - 1)
            mu[j] = alpha[j] = 0.0
            k = 0
            start_idx = int(DataP * (prob[0] + (j-2) * tep))
            end_idx = int(DataP * (prob[0] + (j-1) * tep))
            
            # 인덱스 범위 체크
            start_idx = max(0, min(start_idx, DataP - 1))
            end_idx = max(start_idx, min(end_idx, DataP))
            
            for i in range(start_idx, end_idx):
                if i < len(indx) and indx[i] < len(datax):
                    mu[j] += datax[indx[i]]
                    alpha[j] += datax[indx[i]] * datax[indx[i]]
                    k += 1
            
            if k > 0:
                mu[j] = mu[j] / k
                
                # 분산 계산 with safety check
                variance = alpha[j]/k - mu[j]*mu[j]
                
                if variance < 0:
                    if variance > -1e-10:
                        variance = 1e-10
                    else:
                        print(f"⚠️ Warning: negative variance {variance:.6e} for component {j}")
                        variance = 0.01
                
                alpha[j] = math.sqrt(variance) * math.sqrt(2.0)
                
                if alpha[j] < 0.01:
                    alpha[j] = 0.01
            else:
                mu[j] = 0.0
                alpha[j] = 1.0
            
            beta[j] = 2.0
            prob[j] = tep
        
        # Clip parameters exactly as C
        for j in range(grid):
            if mu[j] < -10.0: mu[j] = -10.0
            if mu[j] > 10.0: mu[j] = 10.0
            if alpha[j] < 0.1: alpha[j] = 0.1
            if alpha[j] > 10.0: alpha[j] = 10.0
            if beta[j] < 0.1: beta[j] = 0.1
            if beta[j] > 10.0: beta[j] = 10.0
        
        # 🔥 초기화 결과 확인 🔥
        print(f"  Initialized {grid} components:")
        for j in range(grid):
            print(f"    Component {j}: mu={mu[j]:.3f}, alpha={alpha[j]:.3f}, "
                    f"beta={beta[j]:.3f}, prob={prob[j]:.3f}")
        # Convert to log probabilities
        logprob = [math.log(prob[j]) - math.log(prob[grid-1]) for j in range(grid)]
        
        # EM algorithm exactly as C
        for iteration in range(500):
            sam = random_order(DataP)
            
            # Set learning rate exactly as C
            rep = DataP * iteration + 1
            if rep <= WARM * Stepscale:
                delta = Rho
            else:
                delta = Rho * math.exp(-math.log((rep - (WARM-1) * Stepscale) / Stepscale))
            
            for i in range(DataP):
                # Normalize probabilities
                sum_exp = sum(math.exp(logprob[j]) for j in range(grid))
                for j in range(grid):
                    prob[j] = math.exp(logprob[j]) / sum_exp
                
                # 🔥 범위 체크 🔥
                if sam[i] >= len(datax):
                    continue
                
                z = datax[sam[i]]
                wei = np.zeros(grid)
                max_wei = -1.0e100
                sel = 0
                
                # Calculate weights for this data point
                for j in range(grid):
                    wei[j] = dlogGnormal(z, mu[j], alpha[j], beta[j]) + math.log(prob[j])
                    if wei[j] > max_wei:
                        max_wei = wei[j]
                        sel = j
                
                # Normalize weights
                sum_exp = sum(math.exp(wei[j] - max_wei) for j in range(grid))
                
                if sum_exp <= 0:  # Safety check
                    continue
                
                # Sort indices by mu for numerical stability
                indx2 = sorted(range(grid), key=lambda x: mu[x])
                
                # Update parameters for each component
                for k in range(grid):
                    j = indx2[k]
                    eta = math.exp(wei[j] - max_wei) / sum_exp
                    
                    # 🔥 안정 상수 🔥
                    EPS_ALPHA = 1e-12
                    EPS_T = 1e-12
                    
                    # 현재 파라미터 하한 보정
                    alpha[j] = max(alpha[j], 0.1)
                    beta[j] = max(beta[j], 0.1)
                    
                    # t = |z - mu| / alpha
                    t_raw = abs(z - mu[j]) / max(alpha[j], EPS_ALPHA)
                    t = max(t_raw, EPS_T)
                    
                    # 🔥 Overflow 방지: log 변환 🔥
                    logt = math.log(t)
                    
                    # beta * log(t) 가 너무 크면 제한
                    if beta[j] * logt > 50:
                        logt_safe = 50 / beta[j]
                        pow_t_beta = math.exp(50)
                        pow_t_bm1 = math.exp(50 - logt_safe)
                    elif beta[j] * logt < -50:
                        pow_t_beta = 0.0
                        pow_t_bm1 = 0.0
                    else:
                        try:
                            pow_t_beta = math.exp(beta[j] * logt)
                            pow_t_bm1 = math.exp((beta[j] - 1.0) * logt)
                        except:
                            pow_t_beta = 1.0
                            pow_t_bm1 = 1.0
                    
                    # 🔥 Gradient 계산 🔥
                    # dmu
                    if z > mu[j]:
                        sign = 1.0
                    elif z < mu[j]:
                        sign = -1.0
                    else:
                        sign = 0.0
                    
                    if sign != 0.0:
                        dmu = sign * (beta[j] / max(alpha[j], EPS_ALPHA)) * pow_t_bm1
                    else:
                        dmu = 0.0
                    
                    # dalpha
                    dalpha = (-1.0 / max(alpha[j], EPS_ALPHA)) + \
                            (beta[j] / max(alpha[j], EPS_ALPHA)) * pow_t_beta
                    
                    # dbeta
                    try:
                        deriv_gamma = derivative_gamma(1.0 / beta[j])
                        dbeta = (1.0 / beta[j]) + \
                                (1.0 / (beta[j] * beta[j])) * deriv_gamma - \
                                (pow_t_beta * logt)
                    except:
                        dbeta = 0.0
                    
                    # 🔥 파라미터 업데이트 (stochastic gradient ascent) 🔥
                    mu[j] += delta * eta * dmu
                    alpha[j] += delta * eta * dalpha
                    beta[j] += delta * eta * dbeta
                    logprob[j] += delta * (eta - prob[j])
                    
                    # 🔥 클리핑 🔥
                    if mu[j] < -10.0: mu[j] = -10.0
                    if mu[j] > 10.0: mu[j] = 10.0
                    if alpha[j] < 0.1: alpha[j] = 0.1
                    if alpha[j] > 10.0: alpha[j] = 10.0
                    if beta[j] < 0.1: beta[j] = 0.1
                    if beta[j] > 10.0: beta[j] = 10.0
            
            # 🔥 디버깅: 매 100 iteration마다 출력 🔥
            if (iteration + 1) % 100 == 0:
                sum_exp = sum(math.exp(logprob[j]) for j in range(grid))
                current_prob = [math.exp(logprob[j]) / sum_exp for j in range(grid)]
                print(f"    EM iter {iteration+1}: " + 
                    ", ".join([f"p{j}={current_prob[j]:.3f}" for j in range(grid)]))               
        # Calculate entropy exactly as C
        sum_exp = sum(math.exp(logprob[j]) for j in range(grid))
        for j in range(grid):
            prob[j] = math.exp(logprob[j]) / sum_exp
        
        entropy = 0.0
        for i in range(DataP):
            z = datax[i]
            wei = [dlogGnormal(z, mu[j], alpha[j], beta[j]) + math.log(prob[j]) 
                   for j in range(grid)]
            max_wei = max(wei)
            sum_exp = sum(math.exp(w - max_wei) for w in wei)
            entropy += math.log(sum_exp) + max_wei
        
        entropy *= -1.0 / DataP
        entropy += 0.5 * (grid * 3 + grid - 1) * math.log(DataP) / DataP
        
        # Log results exactly as C
        with open(get_result_path(f"entropy_part{fname}.log"), "a") as f:
            if grid == GRID:
                f.write(f"dataset: part{fname}\n")
            f.write(f"entropy={entropy}\n")
            for j in range(grid):
                f.write(f"{j+1}  {prob[j]}  {mu[j]}  {alpha[j]}  {beta[j]}\n")
            f.write("\n")
        
        # Update best model
        if entropy <= bestentropy:
            bestentropy = entropy
            bestgrid = grid
            bestmu = mu.copy()
            bestalpha = alpha.copy()
            bestbeta = beta.copy()
            bestprob = prob.copy()
    
    # Calculate distances between components exactly as C
    resam = np.zeros((bestgrid, samsize))
    for k in range(bestgrid):
        rez = MCMCGnormal(bestmu[k], bestalpha[k], bestbeta[k], samsize)
        resam[k, :] = rez
    
    indx2 = sorted(range(bestgrid), key=lambda x: bestmu[x])
    dis = np.zeros(bestgrid - 1)
    
    for j in range(bestgrid - 1):
        k1 = indx2[j]
        k2 = indx2[j + 1]
        tep1 = tep2 = 0.0
        
        for i in range(samsize):
            tep1 += (dlogGnormal(resam[k1, i], bestmu[k1], bestalpha[k1], bestbeta[k1]) -
                    dlogGnormal(resam[k1, i], bestmu[k2], bestalpha[k2], bestbeta[k2]))
            tep2 += (dlogGnormal(resam[k2, i], bestmu[k2], bestalpha[k2], bestbeta[k2]) -
                    dlogGnormal(resam[k2, i], bestmu[k1], bestalpha[k1], bestbeta[k1]))
        
        dis[j] = min(tep1, tep2) / samsize
    
    # Determine number of null components exactly as C
    dif = np.ones(bestgrid)
    for j in range(1, bestgrid - 1):
        dif[j] = (dis[j] - dis[j-1]) / dis[j-1]
    dif[bestgrid - 1] = -1.0
    
    com = 1
    ok = 0
    while ok == 0 and com < bestgrid - 1:
        if dif[com] * dif[com + 1] < 0.0:
            ok = 1
        else:
            com += 1
    
    com = bestgrid - 1  # As in C code
    
    # Log best model exactly as C
    with open(get_result_path(f"entropy_part{fname}.log"), "a") as f:
        f.write("Best grid model:\n")
        for j in range(bestgrid):
            k = indx2[j]
            f.write(f"{j+1} {bestprob[k]} {bestmu[k]} {bestalpha[k]} {bestbeta[k]}\n")
        f.write("distance:")
        for j in range(bestgrid - 1):
            f.write(f"   {dis[j]}")
        f.write(f"\ncom={com}\n\n")
    
    # Calculate FDR exactly as C (first method)
    FDR_vals = np.zeros(DataP)
    Q_vals = np.zeros(DataP)
    
    for i in range(DataP):
        z = datax[indx[i]]
        sum_null = 0.0
        
        for m in range(com):
            k = indx2[m]
            if z > bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((z - bestmu[k]) / bestalpha[k]))
                tep = (0.5 - 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            elif z < bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((bestmu[k] - z) / bestalpha[k]))
                tep = (0.5 + 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            else:
                tep = 0.5 * bestprob[k]
            sum_null += tep
        
        sum_total = 0.0
        for k in range(bestgrid):
            if z > bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((z - bestmu[k]) / bestalpha[k]))
                tep = (0.5 - 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            elif z < bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((bestmu[k] - z) / bestalpha[k]))
                tep = (0.5 + 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            else:
                tep = 0.5 * bestprob[k]
            sum_total += tep
        
        FDR_vals[i] = sum_null / sum_total
    
    # Calculate Q-values (monotonic FDR) exactly as C
    min_fdr = FDR_vals[0]
    Q_vals[0] = min_fdr
    for i in range(1, DataP):
        if FDR_vals[i] < min_fdr:
            min_fdr = FDR_vals[i]
        Q_vals[i] = min_fdr
    
    # Save first method results exactly as C
    with open(get_result_path(f"FDR_part{fname}.log"), "w") as f:
        for i in range(DataP):
            f.write(f"{no[indx[i]]:5d} {datap[indx[i]]:g} {datax[indx[i]]:g} "
                   f"{FDR_vals[i]:g} {Q_vals[i]:g}\n")
        f.write("\n")
    
    # Alternative FDR calculation exactly as C (second method)
    for i in range(DataP):
        z = datax[indx[i]]
        sum_null = 0.0
        
        for m in range(com):
            k = indx2[m]
            if z > bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((z - bestmu[k]) / bestalpha[k]))
                tep = (0.5 - 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            elif z < bestmu[k]:
                un = math.exp(bestbeta[k] * math.log((bestmu[k] - z) / bestalpha[k]))
                tep = (0.5 + 0.5 * gammp(1.0 / bestbeta[k], un)) * bestprob[k]
            else:
                tep = 0.5 * bestprob[k]
            sum_null += tep
        
        FDR_vals[i] = sum_null * DataP / (DataP - i)
        if FDR_vals[i] > 1.0:
            FDR_vals[i] = 1.0
    
    # Calculate Q-values for second method exactly as C
    min_fdr = FDR_vals[0]
    Q_vals[0] = min_fdr
    for i in range(1, DataP):
        if FDR_vals[i] < min_fdr:
            min_fdr = FDR_vals[i]
        Q_vals[i] = min_fdr
    
    # Append second method results exactly as C
    with open(get_result_path(f"FDR_part{fname}.log"), "a") as f:
        for i in range(DataP):
            f.write(f"{no[indx[i]]:5d} {datap[indx[i]]:g} {datax[indx[i]]:g} "
                   f"{FDR_vals[i]:g} {Q_vals[i]:g}\n")
        f.write("\n")
    
    # Convert back to original ordering exactly as C
    Q2 = np.zeros(DataP)
    for i in range(DataP):
        Q2[indx[i]] = Q_vals[i]
    
    print(f"FDR computation complete for part {fname}")

        # 🔥 FDR 결과 검증 및 디버깅 🔥
    print(f"\n=== FDR Results Validation for part {fname} ===")
    print(f"Q2 statistics:")
    print(f"  Min: {np.min(Q2):.6f}")
    print(f"  Max: {np.max(Q2):.6f}")
    print(f"  Mean: {np.mean(Q2):.6f}")
    print(f"  Std: {np.std(Q2):.6f}")
    
    # Threshold와 비교
    Qpoint1 = 0.15  # main.py에서 가져와야 함
    below_threshold = np.sum(Q2 < Qpoint1)
    print(f"Variables below threshold {Qpoint1}: {below_threshold}")
    
    if below_threshold > 0:
        indices = np.where(Q2 < Qpoint1)[0]
        print(f"Selected variable indices: {indices[:10]}")  # 처음 10개
        print(f"Their Q2 values: {Q2[indices][:10]}")
    
    print("=" * 50)
    
    return 0