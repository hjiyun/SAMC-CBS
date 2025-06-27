import numpy as np
import time
import math
from scipy.special import gammainc, gammaln
from scipy.stats import norm
import os

from cost import cost
from metmove2 import metmove
from metropini2 import Metropolis_ini
from lib import inverse_normal_cdf_log

# Constants
pi = 3.14159265
stepscale = 100
DataNum = 50
DataP = 9989

# Parameters
total_iteration = 500000
warm = 10000
savestep = 100
lowE = 47.0
maxE = 60.0
scale = 1.0
rho = 1.0
temperature = 1.0
maxpredictor = 15
maxvar = 15
gamma = 0.85

def gammpln(a, x):
    """
    Calculate log of incomplete gamma function
    """
    if x < a + 1.0:
        # Use series representation
        tail = 1
        result = gammainc(a, x)
        if result <= 0:
            return float('-inf'), tail
        return np.log(result), tail
    else:
        # Use continued fraction
        tail = -1
        result = 1 - gammainc(a, x)
        if result <= 0:
            return float('-inf'), tail
        return np.log(result), tail

def main():
    # Initialize random seed
    np.random.seed(int(time.time()) // 2)
    
    # Initialize variables
    grid = int(np.ceil((maxE - lowE) * scale))
    hist = np.zeros((grid + 1, 5))  # 0-indexed, 5 columns
    refden = np.zeros(grid + 1)
    
    # Global variables
    x = np.zeros(DataP, dtype=int)
    y = np.zeros(DataP, dtype=int)
    truex = np.zeros(DataP, dtype=int)
    bestx = np.zeros(DataP, dtype=int)
    besty = np.zeros(DataP, dtype=int)
    
    # Data matrices
    DataX = np.zeros((DataNum, DataP), dtype=int)
    DataZ = np.zeros((DataNum, DataP), dtype=int)
    DataY = np.zeros(DataNum)
    
    # Other arrays
    mar = np.zeros(DataP)
    mary = np.zeros(DataP)
    pw = np.zeros(DataP)
    fx = np.zeros(DataP)
    indx = np.zeros(DataP, dtype=int)
    cor = np.zeros(DataP)
    
    # Model storage
    modsave = np.zeros((maxvar + 1, DataP), dtype=int)
    fsave = np.full(maxvar + 1, 1e200)
    model = np.zeros(maxpredictor + 1)
    
    # Calculate penalty
    PenaltyC = np.log(DataNum) + 2.0 * gamma * np.log(DataP)
    
    # Create output directory if it doesn't exist
    output_dir = "/home/abcde/c/BSR/result"
    os.makedirs(output_dir, exist_ok=True)
    
    # Log file
    stime = int(time.time()) // 2
    with open(f"{output_dir}/aa2.log", "a") as f:
        f.write(f"random seed={stime} gamma={gamma}\n")
    
    # Load data
    try:
        # Load Y data
        with open("/home/abcde/c/BSR/MSNeg.txt", "r") as f:
            for i in range(DataNum):
                DataY[i] = float(f.readline().strip())
                print(f"{DataY[i]} ", end="")
        print()
        
        # Load X data
        with open("/home/abcde/c/BSR/SNPm.txt", "r") as f:
            for i in range(DataNum):
                DataX[i, 0] = 1  # First column is intercept
                print(f"{DataX[i, 0]} ", end="")
                line = f.readline().strip().split()
                for j in range(1, DataP):
                    DataX[i, j] = int(line[j-1])
                    print(f"{DataX[i, j]} ", end="")
                print()
    
    except FileNotFoundError as e:
        print(f"Data file not found: {e}")
        return 1
    
    # Initialize sample
    min_val = 1e100
    max_val = -1e100
    pw[0] = -np.exp(-0.1)
    
    sum_fx = 0.0
    var_fx = 0.0
    
    for i in range(1, DataP):
        x.fill(0)
        x[0] = x[i] = 1
        fx[i] = cost(x, DataX, DataY, DataNum, DataP, PenaltyC)
        
        if fx[i] < 1e100:
            sum_fx += fx[i]
            var_fx += fx[i] * fx[i]
        
        if fx[i] < min_val:
            min_val = fx[i]
        elif fx[i] > max_val:
            max_val = fx[i]
    
    ave = sum_fx / (DataP - 1)
    var_fx = (var_fx - (DataP - 1) * ave * ave) / (DataP - 2)
    
    for i in range(1, DataP):
        pw[i] = -np.exp(-(fx[i] - min_val) / (5.0 * np.sqrt(var_fx)) - 0.1)
        if pw[i] > -0.0001:
            pw[i] = -0.0001
    
    print(f"min={min_val} max={max_val}")
    
    # Sort by pw values
    indx = np.argsort(pw)  # indices that would sort pw
    
    for j in range(DataP):
        cor[j] = -pw[indx[j]]  # 1(max) ... DataP(min)
        DataZ[:, j] = DataX[:, indx[j]]
    
    # Copy back sorted data
    DataX[:, :] = DataZ[:, :]
    
    # Main loop
    for Repeat in range(1):
        sze = int(np.ceil((maxE - lowE) * scale))
        
        # Initialize reference density
        total_sum = 0.0
        for i in range(sze + 1):
            refden[i] = 1.0
            total_sum += refden[i]
        
        refden /= total_sum
        
        # Initialize histogram
        for i in range(sze + 1):
            hist[i, 0] = lowE + i / scale
            hist[i, 1] = 0.0
            hist[i, 2] = 0.0
            hist[i, 3] = 0.0
        
        # Initialize sample
        x.fill(0)
        y = np.arange(DataP)
        sum_cor = np.sum(cor)
        mar_temp = cor.copy()  # Temporary array for selection
        
        # Select initial variables
        for i in range(2):  # Start with 2 variables
            un = np.random.uniform(0, 1)
            ss = mar_temp[0] / sum_cor
            k = 0
            while un > ss and k < DataP - i:
                k += 1
                if k < len(mar_temp):
                    ss += mar_temp[k] / sum_cor
            
            if k < len(y):
                x[y[k]] = 1
                sum_cor -= mar_temp[k]
                mar_temp = np.delete(mar_temp, k)
                y = np.delete(y, k)
        
        fvalue = cost(x, DataX, DataY, DataNum, DataP, PenaltyC)
        k = 0
        
        # Initialize to feasible region
        while fvalue > maxE:
            x, fvalue = Metropolis_ini(x, fvalue, DataX, DataY, DataNum, DataP, 
                                     PenaltyC, cor, temperature, float('inf'), bestx)
            k += 1
            if k % 500 == 0:
                print(f"Initial iteration k={k} fvalue={fvalue}")
        
        bestvalue = fvalue
        bestx[:] = x[:]
        dim = np.sum(x)
        
        # Calculate initial statistics
        deviance = 2.0 * fvalue - dim * PenaltyC
        un, tail = gammpln(0.5 * (DataNum - dim), 0.5 * deviance)
        z = tail * inverse_normal_cdf_log(un)
        
        # Open output files
        accept_loc = 0.1
        total_loc = 0.1
        totalweight = 0.0
        mar = np.zeros(DataP)  # Reset mar to full size
        fsave.fill(1e200)
        model.fill(0.0)
        
        # Main MCMC loop
        for iter_num in range(1, warm + total_iteration + 1):
            if iter_num <= stepscale:
                delta = rho
            else:
                delta = rho * stepscale / iter_num
            
            x, fvalue, hist, logw = metmove(x, fvalue, hist, delta, DataX, DataY, 
                                          DataNum, DataP, PenaltyC, cor, lowE, maxE, 
                                          scale, temperature, sze, refden, maxpredictor,
                                          bestvalue, bestx, fsave, modsave, maxvar)
            
            if iter_num > warm and iter_num % savestep == 0:
                dim = np.sum(x)
                deviance = 2.0 * fvalue - dim * PenaltyC
                un, tail = gammpln(0.5 * (DataNum - dim), 0.5 * deviance)
                z = tail * inverse_normal_cdf_log(un)
                
                # Convert back to original indices
                y_orig = np.zeros(DataP, dtype=int)
                for i in range(DataP):
                    y_orig[indx[i]] = x[i]
                
                # Write to full log
                with open(f"{output_dir}/aa2.ful", "a") as f:
                    f.write(f" {dim:3d} {deviance:g} {gamma:g} {fvalue:g} {logw:g} {z:g}")
                    for i in range(DataP):
                        if y_orig[i] == 1:
                            f.write(f" {i+1}")
                    f.write("\n")
                
                # Write to summary log
                with open(f"{output_dir}/aa2", "a") as f:
                    f.write(f" {dim:3d} {deviance:g} {gamma:g} {fvalue:g} {logw:g} {z:g}\n")
            
            # Progress output
            if iter_num % 1000 == 0:
                dim = np.sum(x)
                print(f"delta={delta:g} iter={iter_num} min={bestvalue:g} dim={dim} {fvalue:g} {logw:g} {gamma:g}")
            
            # Accumulate statistics
            if iter_num > warm:
                w = np.exp(logw)
                totalweight += w
                mar += x * w
                model[dim] += w
            elif iter_num == warm:
                max_hist = np.max(hist[:, 2])
                hist[:, 2] = hist[:, 2] - max_hist + 5.0
        
        # Finalize results
        if totalweight > 0:
            mar /= totalweight
            model /= totalweight
        
        # Convert back to original variable ordering
        mary = np.zeros(DataP)
        besty = np.zeros(DataP, dtype=int)
        for i in range(DataP):
            mary[indx[i]] = mar[i]
            besty[indx[i]] = bestx[i]
        
        # Normalize histogram
        sum_refden = 0.0
        k0 = 0
        for i in range(sze + 1):
            if hist[i, 3] <= 0.0:
                sum_refden += refden[i]
                k0 += 1
        
        if k0 > 0:
            ave = sum_refden / (sze + 1 - k0)
        else:
            ave = 0.0
        
        for i in range(sze + 1):
            hist[i, 2] = hist[i, 2] + np.log(refden[i] + ave)
        
        max_hist = np.max(hist[:, 2])
        hist[:, 2] -= max_hist
        sum_exp = np.sum(np.exp(hist[:, 2]))
        hist[:, 2] = hist[:, 2] - np.log(sum_exp) + np.log(100.0)
        
        # Calculate mean histogram count
        j = 0
        sum_hist = 0.0
        for i in range(sze + 1):
            if hist[i, 3] > 0:
                j += 1
                sum_hist += hist[i, 3]
        
        if j > 0:
            msum = sum_hist / j
        else:
            msum = 1.0
        
        # Write final results
        with open(f"{output_dir}/aa2.log", "a") as f:
            f.write(f"mutation rate={accept_loc/total_loc:g}\n")
            for i in range(1, maxpredictor + 1):
                f.write(f" {i:2d} {model[i]:g}\n")
            f.write("\n")
            f.write(f"bestvalue={bestvalue:g}\n")
            for i in range(DataP):
                if besty[i] == 1:
                    f.write(f" {i+1}")
            f.write("\n")
            
            for i in range(1, maxvar + 1):
                if fsave[i] < 1e100:
                    bestx_temp = modsave[i].copy()
                    besty_temp = np.zeros(DataP, dtype=int)
                    for j in range(DataP):
                        besty_temp[indx[j]] = bestx_temp[j]
                    
                    f.write(f"dim={i}, fvalue={fsave[i]:g}\n")
                    for j in range(DataP):
                        if besty_temp[j] == 1:
                            f.write(f" {j+1}")
                    f.write("\n")
            f.write("\n")
        
        # Write histogram
        with open(f"{output_dir}/aa2.est", "a") as f:
            f.write(f"delta={delta:g}\n")
            for i in range(sze + 1):
                hist[i, 4] = np.exp(hist[i, 2])
                f.write(f"{i:5d}  {hist[i, 0]:10.6f}  {hist[i, 4]:10.6f}  {hist[i, 3]:10.6f}  {(hist[i, 3]/msum)*100.0:10.6f}  {hist[i, 2]:g}\n")
            f.write("\n\n")
        
        # Write solution
        with open(f"{output_dir}/aa2.sol", "a") as f:
            for i in range(DataP):
                f.write(f" {i+1:5d}  {besty[i]:d}  {mary[i]:g}\n")
            f.write("\n")
    
    print("Analysis completed successfully!")
    return 0

if __name__ == "__main__":
    main()