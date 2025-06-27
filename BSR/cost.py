import numpy as np
from scipy.linalg import inv
import math

def cost(x, DataX, DataY, DataNum, DataP, PenaltyC):
    """
    Calculate EBIC (Extended Bayesian Information Criterion)
    """
    eps = 0.002
    
    # Count dimensions
    dim = np.sum(x)
    
    if dim == 0:
        return float('inf')
    
    # Extract selected variables
    datax = np.zeros((DataNum, dim))
    k = 0
    for j in range(DataP):
        if x[j] == 1:
            datax[:, k] = DataX[:, j]
            k += 1
    
    # Initialize beta using OLS: beta = inv(X'X) * X' * log(mu)
    # X'X
    XtX = np.dot(datax.T, datax)
    
    # Add small regularization for numerical stability
    XtX += np.eye(dim) * 1e-10
    
    try:
        XtX_inv = inv(XtX)
    except np.linalg.LinAlgError:
        return float('inf')
    
    # X'log(mu)
    Xtlog_mu = np.dot(datax.T, np.log(DataY + 0.1))
    
    # beta = inv(X'X) * X'log(mu)
    beta = np.dot(XtX_inv, Xtlog_mu)
    
    # Iterative reweighted least squares (Newton-Raphson)
    disnorm = 1.0
    iter_count = 0
    
    while disnorm > eps and iter_count < 20:
        # log(mu) = X*beta => mu = exp(X*beta)
        mu = np.exp(np.dot(datax, beta))
        
        # Check for overflow
        if np.any(np.dot(datax, beta) > 50.0):
            return float('inf')
        
        W = mu  # Weight matrix (diagonal)
        
        # X'WX
        XtWX = np.dot(datax.T, W[:, np.newaxis] * datax)
        XtWX += np.eye(dim) * 1e-10
        
        try:
            XtWX_inv = inv(XtWX)
        except np.linalg.LinAlgError:
            return float('inf')
        
        # X'(Y-mu)
        Xt_residual = np.dot(datax.T, DataY - mu)
        
        # Update beta
        new_beta = beta + np.dot(XtWX_inv, Xt_residual)
        
        # Check convergence
        disnorm = np.sqrt(np.sum((new_beta - beta)**2))
        beta = new_beta
        iter_count += 1
    
    # Calculate deviance = 2*sum(x*log(x/mu) - (x-mu))
    mu = np.exp(np.dot(datax, beta))
    
    deviance = 0.0
    for k in range(DataNum):
        if DataY[k] > 0:
            deviance += DataY[k] * np.log(DataY[k] / mu[k]) - (DataY[k] - mu[k])
        else:
            deviance += -(DataY[k] - mu[k])
    
    deviance *= 2.0
    
    if deviance <= 0.1:
        deviance = 0.1
    
    return 0.5 * (deviance + dim * PenaltyC)