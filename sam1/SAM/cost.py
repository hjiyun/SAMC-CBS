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

def _not_set_backend(x):
    raise RuntimeError("cost backend not set.")
cost = _not_set_backend