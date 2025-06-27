import numpy as np
from cost import cost

def metmove(x, fvalue, hist, delta, DataX, DataY, DataNum, DataP, PenaltyC, cor, 
           lowE, maxE, scale, temperature, sze, refden, maxpredictor, 
           bestvalue, bestx, fsave, modsave, maxvar):
    """
    Metropolis move function for variable selection
    """
    y = x.copy()
    
    # Separate variables into included (e2) and excluded (e1)
    e1 = []  # excluded variables
    e2 = []  # included variables
    cor1 = []
    cor2 = []
    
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
    
    # Determine update type
    if s2 == maxpredictor:  # full model
        update = 2  # deletion
        pxy = 1.0
    elif s2 <= 1:  # null model
        update = 1  # addition
        pxy = 1.0
    else:
        un = np.random.uniform(0, 1)
        if un < 1.0/3:
            update = 1  # addition
        elif un < 2.0/3:
            update = 2  # deletion
        else:
            update = 3  # exchange
        pxy = 1.0/3
    
    if update == 1:  # Addition
        # Randomly choose one from e1 to add
        if s1 == 0:
            return x, fvalue, hist, 0.0
        
        sum1 = sum(cor1)
        if sum1 <= 0:
            return x, fvalue, hist, 0.0
        
        probs = np.array(cor1) / sum1
        k = np.random.choice(len(e1), p=probs)
        
        y[e1[k]] = 1
        s1r -= 1
        s2r += 1
        pxy *= cor1[k] / sum1
        
        sum2 = 1 - cor1[k]
        for i in range(s2):
            sum2 += 1 - cor2[i]
        pyx = (1 - cor1[k]) / sum2
        
    elif update == 2:  # Deletion
        # Randomly choose one from e2 to delete
        if s2 == 0:
            return x, fvalue, hist, 0.0
        
        weights = [1 - cor2[i] for i in range(s2)]
        sum2 = sum(weights)
        if sum2 <= 0:
            return x, fvalue, hist, 0.0
        
        probs = np.array(weights) / sum2
        k = np.random.choice(len(e2), p=probs)
        
        y[e2[k]] = 0
        pxy *= (1 - cor2[k]) / sum2
        
        s1r += 1
        s2r -= 1
        
        sum1 = cor2[k]
        for i in range(s1):
            sum1 += cor1[i]
        pyx = cor2[k] / sum1
        
    else:  # Exchange
        # Add one variable and delete another
        if s1 == 0 or s2 == 0:
            return x, fvalue, hist, 0.0
        
        # Choose variable to add
        sum1 = sum(cor1)
        if sum1 <= 0:
            return x, fvalue, hist, 0.0
        
        probs1 = np.array(cor1) / sum1
        k1 = np.random.choice(len(e1), p=probs1)
        y[e1[k1]] = 1
        pxy *= cor1[k1] / sum1
        
        # Choose variable to delete
        weights = [1 - cor2[i] for i in range(s2)]
        sum2 = sum(weights)
        if sum2 <= 0:
            return x, fvalue, hist, 0.0
        
        probs2 = np.array(weights) / sum2
        k2 = np.random.choice(len(e2), p=probs2)
        y[e2[k2]] = 0
        pxy *= (1 - cor2[k2]) / sum2
        
        sum1 = sum1 - cor1[k1] + cor2[k2]
        sum2 = sum2 - (1 - cor2[k2]) + (1 - cor1[k1])
        pyx = cor2[k2] * (1 - cor1[k1]) / sum1 / sum2
    
    # Calculate new cost
    fnew = cost(y, DataX, DataY, DataNum, DataP, PenaltyC)
    
    # Calculate histogram indices
    if fnew > maxE:
        k2 = sze
    elif fnew < lowE:
        k2 = 0
    else:
        k2 = int(np.floor((fnew - lowE) * scale))
    
    # Adjust pyx based on model constraints
    if s1r == 0:
        pyx *= 1.0
    elif s2r <= 1:
        pyx *= 1.0
    else:
        pyx *= 1.0/3
    
    # Calculate current histogram index
    if fvalue > maxE:
        k1 = sze
    elif fvalue < lowE:
        k1 = 0
    else:
        k1 = int(np.floor((fvalue - lowE) * scale))
    
    # Calculate acceptance ratio
    r = (hist[k1][2] - hist[k2][2] + 
         (fvalue - fnew) / temperature + 
         np.log(pyx / pxy))
    
    # Accept or reject
    if fnew > 1e100:
        accept = False
    else:
        if r > 0:
            accept = True
        else:
            un = np.random.uniform(0, 1)
            accept = un < np.exp(r)
    
    # Update variables if accepted
    if accept:
        fvalue = fnew
        x = y.copy()
        dim = np.sum(y)
        k1 = k2
        
        # Update best solution
        if fnew < bestvalue:
            bestvalue = fnew
            bestx[:] = y
        
        # Update best solutions by dimension
        if dim <= maxvar:
            if fnew < fsave[dim]:
                fsave[dim] = fnew
                modsave[dim] = y.copy()
    
    # Update histogram
    hist[k1][3] += 1.0
    
    # Get weight
    wei = hist[k1][2]
    
    # Update log-weights
    for i in range(sze + 1):
        if i == k1:
            hist[i][2] += delta * (1.0 - refden[i])
        else:
            hist[i][2] += delta * (0.0 - refden[i])
    
    return x, fvalue, hist, wei