import numpy as np
import math
import random

def ludcmp(a, indx):
    """LU decomposition exactly as in C code"""
    n = a.shape[0]
    d = 1.0
    vv = np.zeros(n)
    TINY = 1.0e-20
    
    # Scale factors
    for i in range(n):
        big = 0.0
        for j in range(n):
            temp = abs(a[i, j])
            if temp > big:
                big = temp
        if big <= 0.0:
            raise ValueError("Singular matrix in ludcmp")
        vv[i] = 1.0 / big
    
    # Main decomposition loop
    for j in range(n):
        for i in range(j):
            sum_val = a[i, j]
            for k in range(i):
                sum_val -= a[i, k] * a[k, j]
            a[i, j] = sum_val
        
        big = 0.0
        imax = j
        for i in range(j, n):
            sum_val = a[i, j]
            for k in range(j):
                sum_val -= a[i, k] * a[k, j]
            a[i, j] = sum_val
            
            dum = vv[i] * abs(sum_val)
            if dum >= big:
                big = dum
                imax = i
        
        if j != imax:
            for k in range(n):
                a[imax, k], a[j, k] = a[j, k], a[imax, k]
            d = -d
            vv[imax] = vv[j]
        
        indx[j] = imax
        if a[j, j] == 0.0:
            a[j, j] = TINY
        
        if j != n - 1:
            dum = 1.0 / a[j, j]
            for i in range(j + 1, n):
                a[i, j] *= dum
    
    return d

def lubksb(a, indx, b):
    """LU back substitution exactly as in C code"""
    n = len(b)
    ii = 0
    
    for i in range(n):
        ip = indx[i]
        sum_val = b[ip]
        b[ip] = b[i]
        if ii != 0:
            for j in range(ii - 1, i):
                sum_val -= a[i, j] * b[j]
        elif sum_val != 0.0:
            ii = i + 1
        b[i] = sum_val
    
    for i in range(n - 1, -1, -1):
        sum_val = b[i]
        for j in range(i + 1, n):
            sum_val -= a[i, j] * b[j]
        b[i] = sum_val / a[i, i]

def matrix_logdet(X):
    """Calculate log determinant exactly as in C code"""
    n = X.shape[0]
    A = X.copy()
    indx = np.zeros(n, dtype=int)
    
    try:
        d = ludcmp(A, indx)
        logdet = 0.0
        for j in range(n):
            logdet += math.log(abs(A[j, j]))
        return logdet
    except:
        return float('inf')

def matrix_inverse(X, Y):
    """Calculate matrix inverse exactly as in C code"""
    n = X.shape[0]
    A = X.copy()
    col = np.zeros(n)
    indx = np.zeros(n, dtype=int)
    
    try:
        d = ludcmp(A, indx)
        
        # Calculate log determinant
        logdet = 0.0
        for j in range(n):
            logdet += math.log(abs(A[j, j]))
        
        # Calculate inverse
        for j in range(n):
            col.fill(0.0)
            col[j] = 1.0
            lubksb(A, indx, col)
            Y[:, j] = col
        
        # Make symmetric exactly as C
        for i in range(n):
            for j in range(n):
                Y[i, j] = (Y[i, j] + Y[j, i]) * 0.5
                Y[j, i] = Y[i, j]
        
        return logdet
    except:
        return float('inf')

def matrix_multiply(A, B, C):
    """Matrix multiplication exactly as in C code"""
    n, p = A.shape
    m = B.shape[1]
    
    for i in range(n):
        for j in range(m):
            C[i, j] = 0.0
            for k in range(p):
                C[i, j] += A[i, k] * B[k, j]

def matrix_vector_prod(A, b, d):
    """Matrix-vector product exactly as in C code"""
    n, p = A.shape
    for i in range(n):
        d[i] = 0.0
        for j in range(p):
            d[i] += A[i, j] * b[j]

def gammln(xx):
    """Calculate ln[Gamma(xx)] exactly as in C code"""
    cof = [76.18009173, -86.50532033, 24.01409822,
           -1.231739516, 0.120858003e-2, -0.536382e-5]
    
    x = xx - 1.0
    tmp = x + 5.5
    tmp -= (x + 0.5) * math.log(tmp)
    ser = 1.0
    
    for j in range(6):
        x += 1.0
        ser += cof[j] / x
    
    return -tmp + math.log(2.50662827465 * ser)

def gser(gamser, a, x, gln):
    """Series representation exactly as in C code"""
    ITMAX = 100
    EPS = 3.0e-7
    
    gln[0] = gammln(a)
    if x <= 0.0:
        if x < 0.0:
            raise ValueError("x less than 0 in gser")
        gamser[0] = 0.0
        return
    else:
        ap = a
        del_val = sum_val = 1.0 / a
        for n in range(1, ITMAX + 1):
            ap += 1.0
            del_val *= x / ap
            sum_val += del_val
            if abs(del_val) < abs(sum_val) * EPS:
                gamser[0] = sum_val * math.exp(-x + a * math.log(x) - gln[0])
                return
        raise ValueError("a too large, ITMAX too small in gser")

def gcf(gammcf, a, x, gln):
    """Continued fraction exactly as in C code"""
    ITMAX = 100
    EPS = 3.0e-7
    
    gln[0] = gammln(a)
    gold = 0.0
    g = 0.0
    fac = 1.0
    b1 = 1.0
    b0 = 0.0
    anf = 0.0
    ana = 0.0
    a1 = x
    a0 = 1.0
    
    for n in range(1, ITMAX + 1):
        an = float(n)
        ana = an - a
        a0 = (a1 + a0 * ana) * fac
        b0 = (b1 + b0 * ana) * fac
        anf = an * fac
        a1 = x * a0 + anf * a1
        b1 = x * b0 + anf * b1
        
        if a1 != 0.0:
            fac = 1.0 / a1
            g = b1 * fac
            if abs((g - gold) / g) < EPS:
                gammcf[0] = math.exp(-x + a * math.log(x) - gln[0]) * g
                return
            gold = g
    
    raise ValueError("a too large, ITMAX too small in gcf")

def gammp(a, x):
    """Incomplete gamma function exactly as in C code"""
    if x < 0.0 or a <= 0.0:
        raise ValueError("Invalid arguments in gammp")
    
    if x < a + 1.0:
        gamser = [0.0]
        gln = [0.0]
        gser(gamser, a, x, gln)
        return gamser[0]
    else:
        gammcf = [0.0]
        gln = [0.0]
        gcf(gammcf, a, x, gln)
        return 1.0 - gammcf[0]

def gasdev():
    """Generate standard normal random variable exactly as in C code"""
    global gasdev_iset, gasdev_gset
    
    if not hasattr(gasdev, 'iset'):
        gasdev.iset = 0
        gasdev.gset = 0.0
    
    if gasdev.iset == 0:
        while True:
            v1 = random.random() * 2.0 - 1.0
            v2 = random.random() * 2.0 - 1.0
            r = v1 * v1 + v2 * v2
            if r < 1.0:
                break
        
        fac = math.sqrt(-2.0 * math.log(r) / r)
        gasdev.gset = v1 * fac
        gasdev.iset = 1
        return v2 * fac
    else:
        gasdev.iset = 0
        return gasdev.gset

def derivative_gamma(z):
    """Digamma function exactly as in C code"""
    epsilon = 3.0e-7
    sum_val = -1.0/z - 0.5772156649  # Euler-Mascheroni constant
    
    delta = 1.0 - 1.0/(1 + z)
    sum_val += delta
    i = 1
    
    while delta > epsilon and i < 1000:
        i += 1
        delta = 1.0/i - 1.0/(i + z)
        sum_val += delta
    
    return sum_val

def dlogGnormal(z, mu, alpha, beta):
    """Log density of generalized normal exactly as in C code"""
    if abs(z - mu) < 1e-10:
        return math.log(beta) - math.log(2.0 * alpha) - gammln(1.0/beta)
    else:
        return (math.log(beta) - math.log(2.0 * alpha) - gammln(1.0/beta) -
                math.exp(beta * math.log(abs(z - mu)/alpha)))

def indexx(arrin):
    """Sort and return indices exactly as in C code"""
    n = len(arrin)
    indx = list(range(n))
    
    # Heapsort implementation matching C code
    l = n // 2
    ir = n - 1
    
    while True:
        if l > 0:
            l -= 1
            indxt = indx[l]
            q = arrin[indxt]
        else:
            indxt = indx[ir]
            q = arrin[indxt]
            indx[ir] = indx[0]
            ir -= 1
            if ir == 0:
                indx[0] = indxt
                return indx
        
        i = l
        j = l * 2 + 1
        
        while j <= ir:
            if j < ir and arrin[indx[j]] < arrin[indx[j + 1]]:
                j += 1
            if q < arrin[indx[j]]:
                indx[i] = indx[j]
                i = j
                j = i * 2 + 1
            else:
                j = ir + 1
        
        indx[i] = indxt

def random_order(n):
    """Generate random permutation exactly as in C code"""
    x = [0] * n
    y = list(range(n))
    m = n
    
    for i in range(n):
        j = 0
        while j < 1 or j > m:
            j = int(random.random() * m) + 1
        x[i] = y[j - 1]  # Convert to 0-indexed
        for k in range(j, m):
            y[k - 1] = y[k]
        m -= 1
    
    return x

def inverse_normal_cdf(p):
    """Inverse normal CDF exactly as in C code"""
    # Handle edge cases
    if p <= 0.0:
        return -20.0
    if p >= 1.0:
        return 20.0
    
    # Coefficients exactly as in C
    a1 = -3.969683028665376e+01
    a2 = 2.209460984245205e+02
    a3 = -2.759285104469687e+02
    a4 = 1.383577518672690e+02
    a5 = -3.066479806614716e+01
    a6 = 2.506628277459239e+00
    
    b1 = -5.447609879822406e+01
    b2 = 1.615858368580409e+02
    b3 = -1.556989798598866e+02
    b4 = 6.680131188771972e+01
    b5 = -1.328068155288572e+01
    
    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e+00
    c4 = -2.549732539343734e+00
    c5 = 4.374664141464968e+00
    c6 = 2.938163982698783e+00
    
    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e+00
    d4 = 3.754408661907416e+00
    
    p_low = 0.02425
    p_high = 1.0 - p_low
    
    try:
        if 0.0 < p < p_low:
            # Lower region
            q = math.sqrt(-2.0 * math.log(p))
            x = (((((c1*q + c2)*q + c3)*q + c4)*q + c5)*q + c6) / ((((d1*q + d2)*q + d3)*q + d4)*q + 1)
        elif p_low <= p <= p_high:
            # Central region
            q = p - 0.5
            r = q * q
            x = (((((a1*r + a2)*r + a3)*r + a4)*r + a5)*r + a6)*q / (((((b1*r + b2)*r + b3)*r + b4)*r + b5)*r + 1.0)
        else:
            # Upper region
            q = math.sqrt(-2.0 * math.log(1.0 - p))
            x = -(((((c1*q + c2)*q + c3)*q + c4)*q + c5)*q + c6) / ((((d1*q + d2)*q + d3)*q + d4)*q + 1.0)
        
        # Refinement exactly as in C
        if 0.0 < p < 1.0:
            e = 0.5 * math.erfc(-x/math.sqrt(2.0)) - p
            u = e * math.sqrt(2.0 * math.pi) * math.exp(x*x/2.0)
            x = x - u/(1.0 + x*u/2.0)
        
        return x
    except:
        # Fallback for any numerical issues
        if p < 0.5:
            return -2.0
        else:
            return 2.0

def MCMCGnormal(mu, alpha, beta, n):
    """MCMC sampling from generalized normal exactly as in C code"""
    z = np.zeros(n)
    x = mu + 0.5 * alpha
    fx = dlogGnormal(x, mu, alpha, beta)
    warm = 50
    
    for i in range(n + warm):
        # Propose new state
        y = x + gasdev() * alpha
        fy = dlogGnormal(y, mu, alpha, beta)
        
        # Accept/reject exactly as C
        r = fy - fx
        if r > 0.0:
            accept = 1
        else:
            un = 0.0
            while un <= 0.0:
                un = random.random()
            if un < math.exp(r):
                accept = 1
            else:
                accept = 0
        
        if accept == 1:
            x = y
            fx = fy
        
        if i >= warm:
            z[i - warm] = x
    
    return z