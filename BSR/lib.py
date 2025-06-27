import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve
from scipy.special import gamma, gammainc, gammaln, erfc, erf
from scipy.stats import norm, t
import math

def matrix_inverse(X):
    """
    Calculate matrix inverse and return log determinant
    """
    try:
        Y = np.linalg.inv(X)
        sign, logdet = np.linalg.slogdet(X)
        return Y, logdet
    except np.linalg.LinAlgError:
        return None, float('-inf')

def matrix_logdet(X):
    """
    Calculate log determinant of matrix X
    """
    sign, logdet = np.linalg.slogdet(X)
    return logdet

def matrix_trace(A):
    """
    Calculate trace of matrix A
    """
    return np.trace(A)

def matrix_multiply(A, B):
    """
    Matrix multiplication: C = A * B
    """
    return np.dot(A, B)

def matrix_vector_prod(A, b):
    """
    Matrix-vector multiplication: d = A * b
    """
    return np.dot(A, b)

def vector_matrix_vector(a, X, b):
    """
    Calculate a^T * X * b
    """
    return np.dot(a, np.dot(X, b))

def copy_vector(a):
    """
    Copy vector a to b
    """
    return a.copy()

def copy_matrix(a):
    """
    Copy matrix a to b
    """
    return a.copy()

def choldc(a):
    """
    Cholesky decomposition
    """
    try:
        L = np.linalg.cholesky(a)
        return L, True
    except np.linalg.LinAlgError:
        return None, False

def loggamma(x):
    """
    Calculate log(Gamma(x))
    """
    return gammaln(x)

def logpum(k):
    """
    Calculate log(k!)
    """
    return gammaln(k + 1)

def Rgamma(a, b):
    """
    Generate random variable from Gamma(a, b)
    """
    return np.random.gamma(a, 1/b)

def Rbeta(b):
    """
    Generate random variable from Beta(1, b)
    """
    return np.random.beta(1, b)

def RDirichlet(a):
    """
    Generate deviates from Dirichlet(a1, a2, ..., ak)
    """
    return np.random.dirichlet(a)

def gasdev():
    """
    Generate standard normal random variable
    """
    return np.random.normal(0, 1)

def Rgasdev(mean, variance):
    """
    Generate normal random variable with given mean and variance
    """
    return np.random.normal(mean, np.sqrt(variance))

def RNORM(mu, Sigma):
    """
    Generate multivariate normal random vector
    """
    return np.random.multivariate_normal(mu, Sigma)

def Rwishart(df, Sigma):
    """
    Generate random matrix from Wishart distribution
    """
    p = Sigma.shape[0]
    A = np.random.normal(0, 1, (p, p))
    A = np.triu(A)
    for i in range(p):
        A[i, i] = np.sqrt(np.random.gamma((df - i) / 2, 2))
    
    L = np.linalg.cholesky(Sigma)
    return np.dot(L, np.dot(A, np.dot(A.T, L.T)))

def dloggamma(x, a, b):
    """
    Calculate log-density of Gamma(a, b)
    """
    return (a - 1) * np.log(x) - b * x + a * np.log(b) - gammaln(a)

def dloggauss(z, mean, variance):
    """
    Calculate log-density of normal distribution
    """
    return -0.5 * np.log(2 * np.pi * variance) - 0.5 * (z - mean)**2 / variance

def dlogstudent(z, k):
    """
    Calculate log-density of Student's t distribution
    """
    return -0.5 * (k + 1) * np.log(1 + z**2 / k)

def DLOGGAUSS(z, mean, variance):
    """
    Calculate log-density of multivariate normal
    """
    p = len(z)
    diff = z - mean
    inv_var, logdet = matrix_inverse(variance)
    if inv_var is None:
        return float('-inf')
    
    quad_form = np.dot(diff, np.dot(inv_var, diff))
    return -0.5 * (logdet + quad_form + p * np.log(2 * np.pi))

def Dlogwishart(D, df, Sigma):
    """
    Calculate log-density of Wishart distribution
    """
    p = D.shape[0]
    inv_sigma, logdet_sigma = matrix_inverse(Sigma)
    if inv_sigma is None:
        return float('-inf')
    
    sign, logdet_D = np.linalg.slogdet(D)
    trace_term = np.trace(np.dot(inv_sigma, D))
    
    log_density = 0.5 * (df - p - 1) * logdet_D
    log_density -= 0.5 * trace_term
    log_density -= 0.5 * df * logdet_sigma
    log_density -= 0.5 * df * p * np.log(2)
    log_density -= 0.25 * p * (p - 1) * np.log(np.pi)
    
    for i in range(p):
        log_density -= gammaln(0.5 * (df - i))
    
    return log_density

def uniform_direction(n):
    """
    Generate uniform direction on unit sphere
    """
    d = np.random.normal(0, 1, n)
    return d / np.linalg.norm(d)

def dmaxclass(z):
    """
    Find index of maximum element
    """
    return np.argmax(z)

def imaxclass(z):
    """
    Find index of maximum element (integer version)
    """
    return np.argmax(z)

def binary_trans(k, l):
    """
    Convert integer k to binary representation with l digits
    """
    return [int(x) for x in format(k, f'0{l}b')]

def logsum(a, b):
    """
    Calculate log(exp(a) + exp(b)) numerically stable
    """
    if a > b:
        return a + np.log(1 + np.exp(b - a))
    else:
        return b + np.log(1 + np.exp(a - b))

def maxvector(x):
    """
    Find maximum value in vector
    """
    return np.max(x)

def minvector(x):
    """
    Find minimum value in vector
    """
    return np.min(x)

def sample_variance(x):
    """
    Calculate sample variance
    """
    return np.var(x, ddof=1)

def gammln(x):
    """
    Calculate ln(Gamma(x))
    """
    return gammaln(x)

def gammp(a, x):
    """
    Incomplete gamma function P(a,x)
    """
    return gammainc(a, x)

def Gaussp(x):
    """
    CDF of standard normal distribution
    """
    return norm.cdf(x)

def diGamma(z):
    """
    Digamma function (derivative of log gamma)
    """
    from scipy.special import digamma
    return digamma(z)

def derivative_gamma(z):
    """
    Same as digamma function
    """
    return diGamma(z)

def dlogGnormal(z, mu, alpha, beta):
    """
    Log-density of generalized normal distribution
    """
    if abs(z - mu) < 1e-10:
        return np.log(beta) - np.log(2 * alpha) - gammaln(1 / beta)
    else:
        return (np.log(beta) - np.log(2 * alpha) - gammaln(1 / beta) - 
                np.exp(beta * np.log(abs(z - mu) / alpha)))

def correlation(z1, z2):
    """
    Calculate correlation coefficient
    """
    return np.corrcoef(z1, z2)[0, 1]

def permut_sample(n):
    """
    Generate random permutation of 1 to n
    """
    return np.random.permutation(np.arange(1, n + 1))

def random_order(n):
    """
    Generate random ordering
    """
    return np.random.permutation(np.arange(1, n + 1))

def subset_sample(M, N):
    """
    Generate subset sample of size M from set 1:N
    """
    return np.random.choice(np.arange(1, N + 1), M, replace=False)

def indexx(arrin):
    """
    Return indices that would sort array
    """
    return np.argsort(arrin)

def inverse_normal_cdf(p):
    """
    Inverse normal CDF (probit function)
    """
    return norm.ppf(p)

def inverse_normal_cdf_log(logp):
    """
    Inverse normal CDF for log probability
    """
    # Convert log probability to probability
    p = np.exp(logp)
    # Handle edge cases
    if p <= 0 or p >= 1:
        if logp < -50:  # Very small probability
            return -np.sqrt(-2 * logp)
        elif logp > -1e-15:  # Very large probability (close to 1)
            return np.sqrt(-2 * np.log(1 - p))
        else:
            return norm.ppf(p)
    return norm.ppf(p)

def inverse_t_cdf(p, n):
    """
    Inverse t-distribution CDF
    """
    return t.ppf(p, n)

def iminimum(d):
    """
    Find minimum value in integer array
    """
    return np.min(d)

def imaximum(d):
    """
    Find maximum value in integer array
    """
    return np.max(d)

def iminmax(d):
    """
    Find both minimum and maximum values
    """
    return np.min(d), np.max(d)

def MCMCGnormal(mu, alpha, beta, n):
    """
    Generate MCMC samples from generalized normal distribution
    """
    samples = []
    x = mu + 0.5 * alpha
    fx = dlogGnormal(x, mu, alpha, beta)
    warm = 50
    
    for i in range(n + warm):
        y = x + gasdev() * alpha
        fy = dlogGnormal(y, mu, alpha, beta)
        
        r = fy - fx
        if r > 0:
            accept = True
        else:
            u = np.random.uniform(0, 1)
            accept = u < np.exp(r)
        
        if accept:
            x = y
            fx = fy
        
        if i >= warm:
            samples.append(x)
    
    return np.array(samples)