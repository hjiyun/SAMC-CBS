"""
Numerical Recipes utility functions converted to Python using NumPy
This module provides memory allocation and basic array operations
"""

import numpy as np
import sys

def nrerror(error_text):
    """
    Error handling function
    """
    print("Numerical Recipes run-time error...")
    print(error_text)
    print("...now exiting to system...")
    sys.exit(1)

def vector(nl, nh):
    """
    Allocate a float vector with range [nl..nh]
    """
    return np.zeros(nh - nl + 1, dtype=np.float32)

def ivector(nl, nh):
    """
    Allocate an int vector with range [nl..nh]
    """
    return np.zeros(nh - nl + 1, dtype=np.int32)

def dvector(nl, nh):
    """
    Allocate a double vector with range [nl..nh]
    """
    return np.zeros(nh - nl + 1, dtype=np.float64)

def matrix(nrl, nrh, ncl, nch):
    """
    Allocate a float matrix with range [nrl..nrh][ncl..nch]
    """
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=np.float32)

def dmatrix(nrl, nrh, ncl, nch):
    """
    Allocate a double matrix with range [nrl..nrh][ncl..nch]
    """
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=np.float64)

def imatrix(nrl, nrh, ncl, nch):
    """
    Allocate an int matrix with range [nrl..nrh][ncl..nch]
    """
    return np.zeros((nrh - nrl + 1, nch - ncl + 1), dtype=np.int32)

def submatrix(a, oldrl, oldrh, oldcl, oldch, newrl, newcl):
    """
    Point a submatrix [newrl..][newcl..] to a[oldrl..oldrh][oldcl..oldch]
    """
    return a[oldrl-newrl:oldrh-newrl+1, oldcl-newcl:oldch-newcl+1]

def free_vector(v, nl, nh):
    """
    Free a vector allocated by vector()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_ivector(v, nl, nh):
    """
    Free an int vector allocated by ivector()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_dvector(v, nl, nh):
    """
    Free a double vector allocated by dvector()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_matrix(m, nrl, nrh, ncl, nch):
    """
    Free a matrix allocated by matrix()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_dmatrix(m, nrl, nrh, ncl, nch):
    """
    Free a double matrix allocated by dmatrix()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_imatrix(m, nrl, nrh, ncl, nch):
    """
    Free an int matrix allocated by imatrix()
    In Python, this is handled automatically by garbage collection
    """
    pass

def free_submatrix(b, nrl, nrh, ncl, nch):
    """
    Free a submatrix allocated by submatrix()
    In Python, this is handled automatically by garbage collection
    """
    pass

def convert_matrix(a, nrl, nrh, ncl, nch):
    """
    Allocate a matrix and point it at the given array
    """
    nrow = nrh - nrl + 1
    ncol = nch - ncl + 1
    return a.reshape(nrow, ncol)

def free_convert_matrix(b, nrl, nrh, ncl, nch):
    """
    Free a matrix allocated by convert_matrix()
    In Python, this is handled automatically by garbage collection
    """
    pass

# Python-specific utility functions that mimic the C behavior
def create_1d_array(size, dtype=np.float64, start_index=1):
    """
    Create a 1D array that can be indexed starting from start_index
    Returns a wrapper that handles the indexing offset
    """
    arr = np.zeros(size, dtype=dtype)
    
    class IndexedArray:
        def __init__(self, array, offset):
            self._array = array
            self._offset = offset
        
        def __getitem__(self, key):
            return self._array[key - self._offset]
        
        def __setitem__(self, key, value):
            self._array[key - self._offset] = value
        
        def __len__(self):
            return len(self._array)
        
        @property
        def array(self):
            return self._array
    
    return IndexedArray(arr, start_index)

def create_2d_array(rows, cols, dtype=np.float64, start_row=1, start_col=1):
    """
    Create a 2D array that can be indexed starting from (start_row, start_col)
    Returns a wrapper that handles the indexing offset
    """
    arr = np.zeros((rows, cols), dtype=dtype)
    
    class Indexed2DArray:
        def __init__(self, array, row_offset, col_offset):
            self._array = array
            self._row_offset = row_offset
            self._col_offset = col_offset
        
        def __getitem__(self, key):
            if isinstance(key, tuple):
                row, col = key
                return self._array[row - self._row_offset, col - self._col_offset]
            else:
                return self._array[key - self._row_offset]
        
        def __setitem__(self, key, value):
            if isinstance(key, tuple):
                row, col = key
                self._array[row - self._row_offset, col - self._col_offset] = value
            else:
                self._array[key - self._row_offset] = value
        
        @property
        def array(self):
            return self._array
        
        @property
        def shape(self):
            return self._array.shape
    
    return Indexed2DArray(arr, start_row, start_col)