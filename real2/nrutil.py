import numpy as np

def nrerror_(error_text):
    """Error handling function"""
    print(f"Numerical Recipes run-time error: {error_text}")
    print("Now exiting to system...")
    exit(1)

def vector_(nl, nh):
    """Allocate float vector with range [nl...nh]"""
    return np.zeros(nh - nl + 1, dtype=np.float32)

def ivector_(nl, nh):
    """Allocate int vector with range [nl...nh]"""
    return np.zeros(nh - nl + 1, dtype=int)

def dvector_(nl, nh):
    """Allocate double vector with range [nl...nh]"""
    return np.zeros(nh - nl + 1, dtype=float)

def matrix_(nrl, nrh, ncl, nch):
    """Allocate float matrix with range [nrl...nrh][ncl...nch]"""
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=np.float32)

def dmatrix_(nrl, nrh, ncl, nch):
    """Allocate double matrix with range [nrl...nrh][ncl...nch]"""
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=float)

def imatrix_(nrl, nrh, ncl, nch):
    """Allocate int matrix with range [nrl...nrh][ncl...nch]"""
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=int)

# Free functions - in Python these are no-ops since garbage collection handles memory
def free_vector_(v, nl, nh):
    """Free vector (no-op in Python)"""
    pass

def free_ivector_(v, nl, nh):
    """Free int vector (no-op in Python)"""
    pass

def free_dvector_(v, nl, nh):
    """Free double vector (no-op in Python)"""
    pass

def free_matrix_(m, nrl, nrh, ncl, nch):
    """Free matrix (no-op in Python)"""
    pass

def free_dmatrix_(m, nrl, nrh, ncl, nch):
    """Free double matrix (no-op in Python)"""
    pass

def free_imatrix_(m, nrl, nrh, ncl, nch):
    """Free int matrix (no-op in Python)"""
    pass

def submatrix_(a, oldrl, oldrh, oldcl, oldch, newrl, newcl):
    """Create submatrix view"""
    rows = oldrh - oldrl + 1
    cols = oldch - oldcl + 1
    return a[oldrl:oldrh+1, oldcl:oldch+1]

def free_submatrix_(b, nrl, nrh, ncl, nch):
    """Free submatrix (no-op in Python)"""
    pass

def convert_matrix_(a, nrl, nrh, ncl, nch):
    """Convert linear array to matrix"""
    nrow = nrh - nrl + 1
    ncol = nch - ncl + 1
    return a.reshape(nrow, ncol)

def free_convert_matrix_(b, nrl, nrh, ncl, nch):
    """Free converted matrix (no-op in Python)"""
    pass