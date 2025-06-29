import numpy as np
import random
import math

def random_index(p):
    """
    Generate random permutation of indices 1 to p
    Corresponds to random_index() in random.c
    
    Parameters:
    p: number of indices
    
    Returns:
    ind: array of randomly permuted indices
    """
    ind = list(range(1, p + 1))  # 1-indexed like C code
    
    for i in range(1, p):
        r = random.random()
        k = math.floor(r * (p + 1 - i)) + 1
        if k > p + 1 - i:
            k = p + 1 - i
        
        # Extract element at position k+i-1
        temp = ind[k + i - 2]  # Adjust for 0-indexing
        
        # Shift elements
        for j in range(i + k - 2, i - 1, -1):
            ind[j] = ind[j - 1]
        
        # Place extracted element at position i
        ind[i - 1] = temp
    
    return ind

# For compatibility with other modules
def random_permutation(n):
    """Generate random permutation of 0 to n-1 (0-indexed)"""
    return list(np.random.permutation(n))

def random_choice(n, size=1, replace=True):
    """Random choice from 0 to n-1"""
    return np.random.choice(n, size=size, replace=replace)