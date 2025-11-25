import numpy as np
import random
import math
import time
from lib import indexx, gasdev
from cost import cost
import metropini2
import metmove2
import os

# Global variables
DataP = 0
DataNum = 0
DataX = None
DataY = None
stepscale = 0
total_iteration = 0
warm = 0
savestep = 0
maxpredictor = 0
maxvar = 0
vn = 0
bestx = None
bestvalue = 0
modsave = None
fsave = None
refden = None
accept_loc = 0
total_loc = 0
cor = None
sze = 0
lowE = 0
maxE = 0
scale = 1.0
rho = 0.3


def save_results(fname, hist, mar, mary, besty, model, fsave, modsave, indx):
    """Save SAMC results to files"""
    
    # 환경변수 또는 기본 경로 사용
    result_dir = os.environ.get(
        "SAMC_RESULT_DIR",
        r"C:/Users/julie/Desktop/SAMC/SAM_logit/result"
    )
    
    # 폴더가 없으면 생성
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
        print(f"Created result directory: {result_dir}")
    
    def get_path(filename):
        return os.path.join(result_dir, filename)
    
    # Save main results log
    filename = get_path(f"ee_part{fname}.log")
    print(f"Saving to: {filename}")
    
    with open(filename, "w") as f:
        f.write(f"SAMC Results for part {fname}\n")
        f.write(f"Mutation rate = {accept_loc / (accept_loc + total_loc):.6f}\n")
        
        # Model size probabilities
        for i in range(1, min(maxpredictor + 1, len(model))):
            f.write(f"{i:2d} {model[i]:.6f}\n")
        f.write("\n")
        
        f.write(f"Best value = {bestvalue:.6f}\n")
        for i in range(DataP):
            if besty[i] == 1:
                f.write(f" {i}")
        f.write("\n")
        
        # Best models for each size
        for i in range(1, min(maxvar + 1, len(fsave))):
            if fsave[i] < 1e200:
                temp_best = modsave[i, :]
                temp_besty = np.zeros(DataP, dtype=int)
                for j in range(DataP):
                    temp_besty[indx[j]] = temp_best[j]
                
                f.write(f"dim={i}, fvalue={fsave[i]:.6f}\n")
                for j in range(DataP):
                    if temp_besty[j] == 1:
                        f.write(f" {j}")
                f.write("\n")
        f.write("\n")
    
    print(f"✓ Saved: {filename}")
    
    # Save energy estimates
    filename = get_path(f"ee_part{fname}.est")
    with open(filename, "w") as f:
        f.write(f"Energy estimates for part {fname}\n")
        for i in range(len(hist)):
            hist[i, 3] = math.exp(hist[i, 1])
            f.write(f"{i:5d}  {hist[i, 0]:10.6f}  {hist[i, 3]:10.6f}  "
                   f"{hist[i, 2]:10.6f}  {hist[i, 1]:g}\n")
        f.write("\n")
    
    print(f"✓ Saved: {filename}")
    
    # Save solution (가장 중요!)
    filename = get_path(f"ee_part{fname}.sol")
    with open(filename, "w") as f:
        for i in range(DataP):
            # 변수번호(1-based), 이진지시자, marginal_probability
            f.write(f"{i+1:5d}  {besty[i]:d}  {mary[i]:.6g}\n")
        f.write("\n")
    
    print(f"✓ Saved: {filename}")
    print(f"Sample marginal probabilities: {mary[:10]}")
    
    # 파일 존재 확인
    sol_file = get_path(f"ee_part{fname}.sol")
    if os.path.exists(sol_file):
        file_size = os.path.getsize(sol_file)
        print(f"✓ File verified: {sol_file} ({file_size} bytes)")
    else:
        print(f"✗ ERROR: File not created: {sol_file}")

def samc(fname, SCALE, energy):
    """
    Main SAMC function
    Corresponds to samc() in samcfunction.c
    
    Parameters:
    fname: file name identifier
    SCALE: energy scale parameter
    energy: energy range
    
    Returns:
    0 for success
    """
    global DataP, DataNum, DataX, DataY, stepscale, total_iteration, warm, savestep
    global maxpredictor, maxvar, vn, bestx, bestvalue, modsave, fsave, refden
    global accept_loc, total_loc, cor, sze, lowE, maxE, scale, rho
    
    print(f"Starting SAMC for part {fname}")
    
    # Set scale
    scale = SCALE
    
    # Calculate grid size
    grid = math.ceil(energy * SCALE)
    sze = grid
    
    # Initialize data structures
    hist = np.zeros((grid + 1, 4))
    refden = np.ones(grid + 1) / (grid + 1)
    
    # Initialize model arrays
    x = np.zeros(DataP, dtype=int)
    y = np.zeros(DataP, dtype=int)
    bestx = np.zeros(DataP, dtype=int)
    besty = np.zeros(DataP, dtype=int)
    
    # Initialize other arrays
    mar = np.zeros(DataP)
    mary = np.zeros(DataP)
    pw = np.zeros(DataP)
    fx = np.zeros(DataP)
    indx = np.zeros(DataP, dtype=int)
    cor = np.zeros(DataP)
    modsave = np.zeros((maxvar + 1, DataP), dtype=int)
    fsave = np.full(maxvar + 1, 1e200)
    model = np.zeros(maxpredictor + 1)
    
    print(f"Grid size: {grid}, DataP: {DataP}, maxpredictor: {maxpredictor}")
    
    # Calculate initial energy bounds and correlations
    min_energy = 1.0e100
    max_energy = -1.0e100
    pw[0] = -math.exp(-0.1)
    
    sum_energy = 0.0
    var_energy = 0.0
    valid_count = 0
    
    # Calculate marginal costs for correlation weights
    for i in range(1, DataP):
        temp_x = np.zeros(DataP, dtype=int)
        temp_x[0] = temp_x[i] = 1  # Include intercept and variable i
        fx[i] = cost(temp_x)
        
        if fx[i] < 1e100:
            sum_energy += fx[i]
            var_energy += fx[i] * fx[i]
            valid_count += 1
            
        if fx[i] < min_energy:
            min_energy = fx[i]
        elif fx[i] > max_energy:
            max_energy = fx[i]
    
    # Set energy bounds
    lowE = min_energy - math.floor(20.0 / SCALE)
    maxE = lowE + energy
    
    # Calculate variance for correlation weights
    if valid_count > 1:
        ave_energy = sum_energy / valid_count
        var_energy = (var_energy - valid_count * ave_energy * ave_energy) / (valid_count - 1)
    else:
        var_energy = 1.0
    
    # Set correlation weights
    for i in range(1, DataP):
        pw[i] = -1.0 * math.exp(-(fx[i] - min_energy) / (5.0 * math.sqrt(var_energy)) - 0.1)
        if pw[i] > -0.0001:
            pw[i] = -0.0001
    
    if DataP == 2:
        pw[1] = -math.exp(-0.1)
    
    print(f"Energy bounds: lowE = {lowE:.3f}, maxE = {maxE:.3f}")
    print(f"Min energy: {min_energy:.3f}, Max energy: {max_energy:.3f}")
    
    # Sort by correlation weights
    temp_pw = [-pw[i] for i in range(DataP)]
    indx = indexx(temp_pw)
    
    for j in range(DataP):
        cor[j] = -1.0 * pw[indx[j]]
    
    # Rearrange data matrix according to sorted order
    DataZ = np.zeros((DataNum, DataP))
    for j in range(DataP):
        for i in range(DataNum):
            DataZ[i, j] = DataX[i, indx[j]]
    
    # Update DataX with sorted data
    DataX[:, :] = DataZ
    
    print(f"Correlation weights calculated and data sorted")
    
    # Update global variables in other modules with calculated values
    metropini2.cor = cor
    metmove2.cor = cor
    metmove2.refden = refden
    metmove2.sze = sze
    metmove2.lowE = lowE
    metmove2.maxE = maxE
    metmove2.scale = scale
    
    # Main SAMC loop
    for Repeat in range(1):  # Original had option for multiple repeats
        
        # Initialize starting model
        x.fill(0)
        temp_y = list(range(DataP))
        sum_cor = sum(cor)
        temp_mar = cor.copy()
        
        # Select initial variables based on correlation weights
        initial_size = math.ceil(1.0 * maxpredictor / 3)
        for i in range(initial_size):
            if sum_cor <= 0:
                break
                
            un = random.random()
            ss = temp_mar[0] / sum_cor
            k = 0
            while un > ss and k < len(temp_y) - 1:
                k += 1
                ss += temp_mar[k] / sum_cor
            
            x[temp_y[k]] = 1
            sum_cor -= temp_mar[k]
            
            # Remove selected variable from candidates
            temp_mar = np.delete(temp_mar, k)
            temp_y.pop(k)
        
        fvalue = cost(x)
        dim = int(sum(x))
        
        print(f"Initial model: {dim} variables, cost = {fvalue:.3f}")
        
        # Warm-up with simple Metropolis
        k = 0
        while k <= 500:
            x, fvalue = metropini2.Metropolis_ini(x, fvalue)
            k += 1
            if fvalue < lowE:
                lowE = fvalue
                maxE = lowE + energy
        
        bestvalue = fvalue
        bestx[:] = x
        
        print(f"After warm-up: best cost = {bestvalue:.3f}")
        
        # Initialize histogram
        for i in range(grid + 1):
            hist[i, 0] = lowE + i / SCALE  # energy value
            hist[i, 1] = 0.0  # estimate of log area
            hist[i, 2] = 0.0  # visit time
            hist[i, 3] = 0.0  # auxiliary
        
        # Initialize counters
        totalweight = 0.0
        delta = 0.0
        accept_loc = total_loc = 0.1
        mar.fill(0.0)
        model.fill(0.0)
        
        # Initialize best models for each size
        for i in range(min(maxvar + 1, len(fsave))):
            fsave[i] = 1e200
        if dim < len(fsave):
            fsave[dim] = bestvalue
            if dim < modsave.shape[0]:
                modsave[dim, :] = x
        
        # Main SAMC iterations
        for iteration in range(1, warm + total_iteration + 1):
            # Check for energy bound warnings
            if iteration == 1 or bestvalue < lowE:
                if bestvalue < lowE:
                    print(f"Warning: adjusting lowE from {lowE:.3f} to {bestvalue - 20/SCALE:.3f}")
                    lowE = bestvalue - math.floor(20.0 / SCALE)
                    maxE = lowE + energy
                    
                    # Reinitialize histogram
                    for i in range(grid + 1):
                        hist[i, 0] = lowE + i / SCALE
                        hist[i, 1] = 0.0
                        hist[i, 2] = 0.0
                        hist[i, 3] = 0.0
                    
                    # Reset reference density
                    sum_ref = 0.0
                    for i in range(grid + 1):
                        refden[i] = 1.0
                        sum_ref += refden[i]
                    for i in range(grid + 1):
                        refden[i] /= sum_ref
                    
                    totalweight = 0.0
                    accept_loc = total_loc = 0.1
                    mar.fill(0.0)
                    model.fill(0.0)
            
            # Set learning rate
            if iteration <= stepscale:
                delta = rho
            else:
                decay_factor = math.exp(-0.5 * math.log((iteration - stepscale + 1) / stepscale))
                delta = rho * decay_factor
                delta = max(delta, rho * 0.01)
            
            # Perform SAMC move
            wei = 0.0
            x, fvalue, dim, wei = metmove2.metmove(x, fvalue, hist, delta, wei, dim)
            
            # Progress reporting
            if iteration % max(1000, (warm + total_iteration) // 20) == 0:
                acceptance_rate = accept_loc / (accept_loc + total_loc)
                print(f"Iteration {iteration}/{warm + total_iteration}: "
                    f"acc={acceptance_rate:.3f}, best={bestvalue:.3f}, dim={dim}")
            
            # 🔥 Warm-up 완료 시 histogram 정규화 🔥
            if iteration == warm:
                print(f"\n=== Warm-up complete at iteration {warm} ===")
                
                # 🔥 방법 1: 최댓값을 0 근처로 정규화 🔥
                max_weight = -1e100
                for i in range(grid + 1):
                    if hist[i, 2] > 0 and hist[i, 1] > max_weight:  # 방문한 적 있는 것만
                        max_weight = hist[i, 1]
                
                if max_weight > -1e100:
                    # 최댓값을 0으로 shift
                    for i in range(grid + 1):
                        hist[i, 1] = hist[i, 1] - max_weight
                    print(f"Histogram normalized: max_weight was {max_weight:.3f}, now 0.0")
                else:
                    print("⚠️ WARNING: No histogram entries were visited during warm-up!")
                    # 모든 weight를 0으로 초기화
                    for i in range(grid + 1):
                        hist[i, 1] = 0.0
                
                # 🔥 히스토그램 상태 출력 🔥
                visited = np.sum(hist[:, 2] > 0)
                print(f"Histogram status:")
                print(f"  Visited bins: {visited}/{grid+1}")
                print(f"  Weight range: [{np.min(hist[:, 1]):.3f}, {np.max(hist[:, 1]):.3f}]")
                
                # 🔥 방문하지 않은 bin이 너무 많으면 경고 🔥
                if visited < (grid + 1) * 0.3:
                    print(f"⚠️ WARNING: Only {visited}/{grid+1} bins visited during warm-up!")
                    print(f"   Consider increasing warm-up iterations or adjusting energy range")
                        
            # 🔥 Collect samples after warm-up 🔥
            if iteration > warm:
                if wei > 50:
                    print(f"⚠️ Warning at iter {iteration}: wei={wei:.3f} too large, capping to 50")
                    wei = 50
                elif wei < -50:
                    # 너무 작은 weight는 무시하지 말고 최소값으로 처리
                    wei = -50
                
                w = math.exp(wei)
                
                if w < 1e-20:
                    w = 1e-20
                
                if not np.isfinite(w):
                    print(f"⚠️ Warning at iter {iteration}: w is not finite, wei={wei:.3f}")
                    w = 1e-20  # 0 대신 최소값 사용
                
                # 첫 샘플 디버깅
                if iteration == warm + 1:
                    print(f"\n=== First sample collected ===")
                    print(f"wei={wei:.3f}, w={w:.6e}")
                    print(f"Model size: {dim}, includes vars: {np.where(x==1)[0][:10]}")
                
                totalweight += w
                
                # Marginal probability 업데이트
                for j in range(DataP):
                    mar[j] += x[j] * w
                
                # 🔥 Model size distribution 업데이트 (범위 체크) 🔥
                if dim <= maxpredictor and dim < len(model):
                    model[dim] += w
                    if (iteration - warm) % 5000 == 0:
                        print(f"Iter {iteration}: totalweight={totalweight:.6e}, "
                            f"avg_mar={np.mean(mar)/totalweight if totalweight > 0 else 0:.6e}, "
                            f"wei={wei:.3f}, w={w:.6e}")
                elif dim > maxpredictor:
                    if iteration == warm + 1 or iteration % 10000 == 0:
                        print(f"⚠️ Warning: dim={dim} exceeds maxpredictor={maxpredictor}")
                
                # 중간 체크
                if (iteration - warm) % 5000 == 0:
                    print(f"Iter {iteration}: totalweight={totalweight:.3f}, "
                        f"avg_mar={np.mean(mar):.6f}, nonzero_mar={np.sum(mar>0)}")
                    print(f"  mar[0:10]={mar[:10]}")
                    print(f"  model_size_dist[0:10]={model[:10]}")

        # 🔥 최종 결과 처리 전 확인 🔥
        print(f"\n=== SAMC Loop Complete ===")
        print(f"Total iterations: {warm + total_iteration}")
        print(f"Samples collected: {total_iteration}")
        print(f"Total weight accumulated: {totalweight:.6f}")
        print(f"Raw mar statistics:")
        print(f"  Min: {np.min(mar):.6f}")
        print(f"  Max: {np.max(mar):.6f}")
        print(f"  Mean: {np.mean(mar):.6f}")
        print(f"  Non-zero count: {np.sum(mar > 0)}")
        print(f"Raw mar (first 20): {mar[:20]}")

        # Process results
        if totalweight > 1e-10:  # 🔥 더 작은 threshold 🔥
            print(f"\nNormalizing by totalweight={totalweight:.6f}")
            for i in range(DataP):
                mar[i] /= totalweight
            for i in range(min(len(model), maxpredictor + 1)):  # 🔥 범위 체크 🔥
                if totalweight > 0:
                    model[i] /= totalweight
            
            print(f"Normalized mar statistics:")
            print(f"  Min: {np.min(mar):.6f}")
            print(f"  Max: {np.max(mar):.6f}")
            print(f"  Mean: {np.mean(mar):.6f}")
            print(f"Normalized mar (first 20): {mar[:20]}")
        else:
            print("⚠️ CRITICAL WARNING: totalweight is ~0! Using fallback.")
            print(f"This means exp(wei) was always ~0")
            print(f"Check: wei values, histogram weights, SAMC move acceptance")
            # Fallback: uniform prior
            mar.fill(1.0 / DataP)
            print(f"Using uniform fallback: mar={mar[0]:.6f}")

        # Convert back to original variable indices
        print(f"\nConverting to original indices...")
        for i in range(DataP):
            mary[indx[i]] = mar[i]

        for i in range(DataP):
            besty[indx[i]] = bestx[i]

        print(f"Final mary statistics:")
        print(f"  Min: {np.min(mary):.6f}")
        print(f"  Max: {np.max(mary):.6f}")
        print(f"  Mean: {np.mean(mary):.6f}")
        print(f"  Non-zero count: {np.sum(mary > 0)}")
        print(f"Final mary (first 20): {mary[:20]}")
        
        # Normalize histogram for output
        sum_ref = 0.0
        k0 = 0
        for i in range(grid + 1):
            if hist[i, 2] <= 0.0:
                sum_ref += refden[i]
                k0 += 1
        
        if k0 > 0:
            ave_ref = sum_ref / (grid + 1 - k0)
        else:
            ave_ref = 0.0
        
        for i in range(grid + 1):
            hist[i, 1] = hist[i, 1] + math.log(refden[i] + ave_ref)
        
        max_weight = hist[0, 1]
        for i in range(1, grid + 1):
            if hist[i, 1] > max_weight:
                max_weight = hist[i, 1]
        
        sum_exp = 0.0
        for i in range(grid + 1):
            hist[i, 1] -= max_weight
            sum_exp += math.exp(hist[i, 1])
        
        for i in range(grid + 1):
            hist[i, 1] = hist[i, 1] - math.log(sum_exp) + math.log(100.0)
    
    # Save results
    save_results(fname, hist, mar, mary, besty, model, fsave, modsave, indx)
    
    print(f"SAMC completed. Best value: {bestvalue:.3f}")
    print(f"Acceptance rate: {accept_loc / (accept_loc + total_loc):.3f}")
    print(f"\n=== Saving results for part {fname} ===")
    save_results(fname, hist, mar, mary, besty, model, fsave, modsave, indx)
    print(f"=== Results saved successfully ===\n")
    
    print(f"SAMC completed. Best value: {bestvalue:.3f}")
    print(f"Acceptance rate: {accept_loc / (accept_loc + total_loc):.3f}")
    return 0

def save_results(fname, hist, mar, mary, besty, model, fsave, modsave, indx):
    """Save SAMC results to files"""

    # 결과 폴더 지정
    result_dir = r"C:/Users/julie/Desktop/SAMC/SAM_logit/result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    # 파일 경로 생성 함수
    def get_path(filename):
        return os.path.join(result_dir, filename)

    # Save main results log
    filename = get_path(f"ee_part{fname}.log")
    with open(filename, "w") as f:
        f.write(f"SAMC Results for part {fname}\n")
        f.write(f"Mutation rate = {accept_loc / (accept_loc + total_loc):.6f}\n")

        # Model size probabilities
        for i in range(1, maxpredictor + 1):
            f.write(f"{i:2d} {model[i]:.6f}\n")
        f.write("\n")

        f.write(f"Best value = {bestvalue:.6f}\n")
        for i in range(DataP):
            if besty[i] == 1:
                f.write(f" {i}")
        f.write("\n")

        # Best models for each size
        for i in range(1, maxvar + 1):
            if fsave[i] < 1e200:
                temp_best = modsave[i, :]
                temp_besty = np.zeros(DataP, dtype=int)
                for j in range(DataP):
                    temp_besty[indx[j]] = temp_best[j]

                f.write(f"dim={i}, fvalue={fsave[i]:.6f}\n")
                for j in range(DataP):
                    if temp_besty[j] == 1:
                        f.write(f" {j}")
                f.write("\n")
        f.write("\n")

    # Save energy estimates
    filename = get_path(f"ee_part{fname}.est")
    with open(filename, "w") as f:
        f.write(f"Energy estimates for part {fname}\n")
        for i in range(len(hist)):
            hist[i, 3] = math.exp(hist[i, 1])
            f.write(f"{i:5d}  {hist[i, 0]:10.6f}  {hist[i, 3]:10.6f}  "
                    f"{hist[i, 2]:10.6f}  {hist[i, 1]:g}\n")
        f.write("\n")

    # Save solution
    filename = get_path(f"ee_part{fname}.sol")
    with open(filename, "w") as f:
        for i in range(DataP):
            # C 코드와 동일한 형식: 변수번호, 이진지시자, marginal_probability
            f.write(f"{i+1:5d}  {besty[i]:d}  {mary[i]:.6g}\n")
        f.write("\n")

    print(f"SAMC results saved to {result_dir}")
    print(f"Sample marginal probabilities: {mary[:5]}")
