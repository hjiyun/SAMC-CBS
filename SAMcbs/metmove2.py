import numpy as np
import random
import math
from cost import cost

# Global variables (set by main module)
DataP = 0
maxpredictor = 0
maxvar = 0
bestx = None
bestvalue = 0
fsave = None
modsave = None
accept_loc = 0
total_loc = 0
cor = None
temperature = 1.0
refden = None
sze = 0
lowE = 0
maxE = 0
scale = 1.0

def metmove(x, fvalue, hist, delta, wei, dim):
    """
    Metropolis move function with SAMC weight updates
    Corresponds to metmove() in metmove2.c
    
    Parameters:
    x: current model (binary array)
    fvalue: current function value (passed by reference in C)
    hist: energy histogram
    delta: learning rate
    wei: weight (passed by reference in C)
    dim: model dimension (passed by reference in C)
    
    Returns:
    updated x, fvalue, dim, wei
    """
    global DataP, maxpredictor, maxvar, bestx, bestvalue, fsave, modsave
    global accept_loc, total_loc, cor, temperature, refden, sze
    global lowE, maxE, scale
    
    # Copy current state
    y = x.copy()
    
    # Find included and excluded variables
    e1 = []  # excluded variables
    e2 = []  # included variables
    cor1 = []  # correlations for excluded
    cor2 = []  # correlations for included
    
    for i in range(DataP):
        if y[i] == 0:
            e1.append(i)
            cor1.append(cor[i])
        else:
            e2.append(i)
            cor2.append(cor[i])
    
    s1 = len(e1)  # number of excluded variables
    s2 = len(e2)  # number of included variables
    s1r = s1
    s2r = s2
    
    # Determine move type based on current model size
    if s2 >= maxpredictor:  # full model
        update = 2  # deletion
        pxy = 1.0
    elif s2 <= 1:  # null model
        update = 1  # addition
        pxy = 1.0
    else:
        un = random.random()
        if un < 1.0/3:
            update = 1  # addition
        elif un < 2.0/3:
            update = 2  # deletion
        else:
            update = 3  # exchange
        pxy = 1.0/3
    
    if update == 1:  # Addition move
        if s1 == 0:
            return x, fvalue, dim, wei
        
        # Randomly choose one from e1 to add based on correlation
        sum1 = sum(cor1)
        if sum1 == 0:
            return x, fvalue, dim, wei
        
        k = 0
        ss = cor1[0] / sum1
        un = random.random()
        while un > ss and k < s1 - 1:
            k += 1
            ss += cor1[k] / sum1
        
        y[e1[k]] = 1
        s1r -= 1
        s2r += 1
        pxy *= cor1[k] / sum1
        
        # Calculate reverse probability
        sum2 = 1 - cor1[k]
        for i in range(s2):
            sum2 += 1 - cor2[i]
        pyx = (1 - cor1[k]) / sum2
    
    elif update == 2:  # Deletion move
        if s2 == 0:
            return x, fvalue, dim, wei
        
        # Randomly choose one from e2 to delete based on (1 - correlation)
        sum2 = sum(1 - c for c in cor2)
        if sum2 == 0:
            return x, fvalue, dim, wei
        
        k = 0
        ss = (1 - cor2[0]) / sum2
        un = random.random()
        while un > ss and k < s2 - 1:
            k += 1
            ss += (1 - cor2[k]) / sum2
        
        y[e2[k]] = 0
        pxy *= (1 - cor2[k]) / sum2
        
        s1r += 1
        s2r -= 1
        
        # Calculate reverse probability
        sum1 = cor2[k]
        for i in range(s1):
            sum1 += cor1[i]
        pyx = cor2[k] / sum1
    
    else:  # Exchange move
        if s1 == 0 or s2 == 0:
            return x, fvalue, dim, wei
        
        # Add variable from e1
        sum1 = sum(cor1)
        if sum1 == 0:
            return x, fvalue, dim, wei
        
        k1 = 0
        ss = cor1[0] / sum1
        un = random.random()
        while un > ss and k1 < s1 - 1:
            k1 += 1
            ss += cor1[k1] / sum1
        
        y[e1[k1]] = 1
        pxy *= cor1[k1] / sum1
        
        # Remove variable from e2
        sum2 = sum(1 - c for c in cor2)
        if sum2 == 0:
            return x, fvalue, dim, wei
        
        k2 = 0
        ss = (1 - cor2[0]) / sum2
        un = random.random()
        while un > ss and k2 < s2 - 1:
            k2 += 1
            ss += (1 - cor2[k2]) / sum2
        
        y[e2[k2]] = 0
        pxy *= (1 - cor2[k2]) / sum2
        
        # Calculate reverse probability
        sum1_new = sum1 - cor1[k1] + cor2[k2]
        sum2_new = sum2 - (1 - cor2[k2]) + (1 - cor1[k1])
        pyx = (cor2[k2] * (1 - cor1[k1])) / (sum1_new * sum2_new)
    
    # Calculate new function value
    fnew = cost(y)
    
    # Map energies to grid indices
    if fvalue > maxE:
        k1 = sze
    elif fvalue < lowE:
        k1 = 0
    else:
        k1 = int((fvalue - lowE) * scale)
    
    if fnew > maxE:
        k2 = sze
    elif fnew < lowE:
        k2 = 0
    else:
        k2 = int((fnew - lowE) * scale)
    
    # Ensure indices are within bounds
    k1 = max(0, min(k1, sze))
    k2 = max(0, min(k2, sze))
    
    # Adjust reverse probability based on model size constraints
    if s1r == 0:
        pyx *= 1.0
    elif s2r <= 1:
        pyx *= 1.0
    else:
        pyx *= 1.0/3
    
    # Metropolis acceptance criterion with SAMC weights
    r = (hist[k1, 1] - hist[k2, 1] + 
         (fvalue - fnew) / temperature + 
         math.log(pyx / pxy))
    
    if fnew > 1e100:
        accept = 0
    else:
        if r > 0.0:
            accept = 1
        else:
            un = random.random()
            if un < math.exp(r):
                accept = 1
            else:
                accept = 0
    
    # Update if accepted
    if accept:
        fvalue = fnew
        x[:] = y
        dim = int(sum(y))
        accept_loc += 1.0
        k1 = k2
    else:
        total_loc += 1.0
    
    # Update histogram visit count
    hist[k1, 2] += 1.0
    
    # Check for weight overflow
    if hist[k1, 1] > 200.0:
        print(f"Warning: weight is too large, k1={k1}, logwei={hist[k1, 1]}")
    
    wei = hist[k1, 1]
    if random.random() < 0.001:  # 0.1% 확률로 출력
        print(f"[metmove] k1={k1}, wei={wei:.3f}, dim={dim}, accept={accept}")
    
    # SAMC log-weight updating
    for i in range(sze + 1):
        if i == k1:
            hist[i, 1] += delta * (1.0 - refden[i])
        else:
            hist[i, 1] += delta * (0.0 - refden[i])
    
    # SAMC log-weight updating
    for i in range(sze + 1):
        if hist[i, 1] > 50:
            hist[i, 1] = 50
        elif hist[i, 1] < -50:
            hist[i, 1] = -50
    
    # Update best solution if improved
    if accept:
        if fnew < bestvalue:
            bestvalue = fnew
            bestx[:] = y
        
        # Update best solution for each model size
        if dim <= maxvar and dim < len(fsave):
            if fnew < fsave[dim]:
                fsave[dim] = fnew
                if dim < modsave.shape[0]:
                    modsave[dim, :] = y
    
    return x, fvalue, dim, wei