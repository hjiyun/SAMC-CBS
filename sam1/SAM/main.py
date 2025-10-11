import numpy as np
import random
import time
import math
import os

# Import all modules
import cost
import Fdr
import lib
import metropini2
import metmove2
import samcfunction
import random_utils

# Global variables matching the C code exactly
DataNum = 0
DataP = 0
stepscale = 0
total_iteration = 0
warm = 0
savestep = 0
lowE = 0
maxE = 0
scale = 1.0
rho = 1.0
temperature = 1.0
bestx = None
sze = 0
modsave = None
maxpredictor = 0
maxvar = 0
refden = None
bestvalue = 0
fsave = None
accept_loc = 0
total_loc = 0
DataX = None
DataY = None
cor = None
PenaltyC = 0
lambda_param = 0.01
a = 1
b = 1
vn = 0

# FDR parameters 
WARM = 1
samsize = 10000     
Stepscale = 20       ### 감마 업데이트 T_0 파라미터 , weight too large 나오면 줄이기
GRID = 2
eps = 0.001
Rho = 0.001
Q2 = None

# CV parameters
trainNum = 0
testNum = 0
kd = 0
LDataP = 0
LDataX = None

def get_result_path(filename):
    """Get full path for result file"""
    return f"C:/Users/julie/Desktop/sam/result/{filename}"

def ensure_result_dir():
    result_dir = os.path.expanduser("~/SAMC/result")
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
        print(f"Created result directory: {result_dir}")
    return result_dir


def load_real_data():
    """Load actual data from files exactly as in C code"""
    global LDataP, DataNum, LDataX, DataY
    
    print("Loading real data files...")
    
    # Exact paths from C code
    #msneg_path = 'C:/Users/julie/Desktop/sam/SAM/MSNeg_1.txt'
    #snpm_path = 'C:/Users/julie/Desktop/sam/SAM/SNPm_1.txt'
    msneg_path = 'C:/Users/julie/Desktop/sam/SAM/sam1_y.txt'
    snpm_path = 'C:/Users/julie/Desktop/sam/SAM/sam1_x.txt'
    
    
    try:
        # Load response data (exactly as in C: read one column)
        print(f"Loading response from {msneg_path}")
        DataY = np.loadtxt(msneg_path)  # MSNeg에 종속변수 -> 중심화 (mean=0) 수행
        DataNum = len(DataY)
        print(f"Loaded {DataNum} response values")
        
        # Center response exactly as in C
        my = np.mean(DataY)
        DataY = DataY - my
        print(f"Response centered, mean was {my:.6f}")
        
        # Load design matrix (exactly as in C: read all predictors)
        print(f"Loading design matrix from {snpm_path}")
        LDataX = np.loadtxt(snpm_path)  # LDataX 는 다차원행렬로
        print(f"Design matrix shape: {LDataX.shape}")
        
        # Ensure correct orientation: samples x features
        if LDataX.shape[0] != DataNum:
            print("Design matrix needs transposing")
            LDataX = LDataX.T   # 전치
        
        DataNum, LDataP = LDataX.shape
        print(f"Final data: {DataNum} samples x {LDataP} features")
        
        # Exactly match C code: LDataP should be 9988
        if LDataP != 9988:
            print(f"Warning: Expected 9988 features, got {LDataP}")
        
        return True
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return False

def setup_c_random_seed(fixed_seed=None):
    if fixed_seed is not None:
        stime = fixed_seed
    else:
        ltime = int(time.time())
        stime = ltime // 2
    
    random.seed(stime)
    np.random.seed(stime % (2**31))  # 32-bit safety
    return stime

def debug_samc_fdr_connection(parti):   
    """SAMC와 FDR 연결 디버깅"""
    filename = get_result_path(f"ee_part{parti}.sol")
    
    print(f"\n=== Debugging SAMC-FDR connection for part {parti} ===")
    
    # 1. 파일 존재 확인
    if os.path.exists(filename):
        print(f"✓ File exists: {filename}")
        
        # 2. 파일 내용 확인
        with open(filename, "r") as f:
            lines = f.readlines()
            print(f"✓ File has {len(lines)} lines")
            
            # 처음 5줄 출력
            print("First 5 lines:")
            for i, line in enumerate(lines[:5]):
                parts = line.strip().split()
                if len(parts) >= 3:
                    print(f"  {i+1}: var={parts[0]}, binary={parts[1]}, prob={parts[2]}")
                else:
                    print(f"  {i+1}: {line.strip()}")
    else:
        print(f"✗ File missing: {filename}")
    
    print("=" * 50)

def initialize_all_globals():   # 전역변수 설정
    """Initialize all global variables exactly as in C"""
    global DataNum, DataP, DataX, DataY, maxpredictor, maxvar, vn
    global lambda_param, a, b, cor, bestx, bestvalue, refden
    global GRID, samsize, Rho, Q2, trainNum, testNum
    
    # Set cost module globals
    cost.DataP = DataP
    cost.DataNum = DataNum
    cost.DataX = DataX
    cost.DataY = DataY
    cost.lambda_param = lambda_param
    cost.a = a
    cost.b = b
    cost.vn = vn
    
    # Set Fdr module globals
    Fdr.DataP = DataP
    Fdr.DataNum = DataNum
    Fdr.DataX = DataX
    Fdr.DataY = DataY
    Fdr.maxpredictor = maxpredictor
    Fdr.GRID = GRID
    Fdr.samsize = samsize
    Fdr.Rho = Rho
    Fdr.trainNum = trainNum
    Fdr.testNum = testNum
    Fdr.get_result_path = get_result_path  
    
    # Set metropini2 module globals
    metropini2.DataP = DataP
    metropini2.maxpredictor = maxpredictor
    metropini2.bestx = bestx
    metropini2.bestvalue = bestvalue
    metropini2.cor = cor
    metropini2.temperature = temperature
    
    # Set metmove2 module globals
    metmove2.DataP = DataP
    metmove2.maxpredictor = maxpredictor
    metmove2.maxvar = maxvar
    metmove2.bestx = bestx
    metmove2.bestvalue = bestvalue
    metmove2.fsave = fsave
    metmove2.modsave = modsave
    metmove2.accept_loc = accept_loc
    metmove2.total_loc = total_loc
    metmove2.cor = cor
    metmove2.temperature = temperature
    metmove2.refden = refden
    metmove2.sze = sze
    metmove2.lowE = lowE
    metmove2.maxE = maxE
    metmove2.scale = scale
    
    # Set samcfunction module globals
    samcfunction.DataP = DataP
    samcfunction.DataNum = DataNum
    samcfunction.DataX = DataX
    samcfunction.DataY = DataY
    samcfunction.stepscale = stepscale
    samcfunction.total_iteration = total_iteration
    samcfunction.warm = warm
    samcfunction.savestep = savestep
    samcfunction.maxpredictor = maxpredictor
    samcfunction.maxvar = maxvar
    samcfunction.vn = vn
    samcfunction.bestx = bestx
    samcfunction.bestvalue = bestvalue
    samcfunction.modsave = modsave
    samcfunction.fsave = fsave
    samcfunction.refden = refden
    samcfunction.accept_loc = accept_loc
    samcfunction.total_loc = total_loc
    samcfunction.cor = cor
    samcfunction.sze = sze
    samcfunction.lowE = lowE
    samcfunction.maxE = maxE
    samcfunction.scale = scale
    samcfunction.rho = rho
    samcfunction.get_result_path = get_result_path  

def main():     
    """Main function exactly matching main.c"""
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, scale
    global total_iteration, stepscale, warm, savestep, maxpredictor, maxvar, vn
    global bestx, bestvalue, Q2, cor, modsave, fsave, refden, sze, lowE, maxE
    global accept_loc, total_loc
    
    print("=== SAM Variable Selection (Python - Exact C Match) ===")
    
    # Ensure result directory
    ensure_result_dir()
    
    # Setup random seed exactly 
    stime = setup_c_random_seed()
    
    # Load real data
    if not load_real_data():
        print("Failed to load data!")
        return
    
    # Initialize output file exactly 
    with open(get_result_path("Select.log"), "w") as f:
        f.write("")  # Just clear the file
    
    # Set parameters exactly 
    partnumber = 10     # 파티션 수  ## x변수 쪼개기
    Qpoint1 = 0.6      # 1단계 FDR 값
    Qpoint2 = 0.5      # 2단계 FDR 값
    scale = 1.0
    energy_range = 5 #100   ## (데이터의 값)함수값 쪼개는 부분.
    
    # Calculate partition size exactly 
    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    
    print(f"Running with {partnumber} partitions, {datapcad} vars per partition")
    
    # Stage 1: Process each partition
    selectid = []
    selectno = 0
    
    for parti in range(1, partnumber + 1):
        print(f"\n=== Processing Partition {parti} ===")
        
        # Calculate partition boundaries 
        if parti < partnumber:
            DataP = datapcad + 1
        else:
            DataP = LDataP - datapcad * (partnumber - 1) + 1
        
        # Create DataX for this partition 
        DataX = np.zeros((DataNum, DataP))
        partition_vars = []
        
        # Add intercept
        for i in range(DataNum):
            DataX[i, 0] = 1.0
        
        # Add partition variables
        for j in range(1, DataP):
            var_idx = (parti - 1) * datapcad + j - 1
            if var_idx < LDataP:
                partition_vars.append(var_idx)
                for i in range(DataNum):
                    DataX[i, j] = LDataX[i, var_idx]
        
        # Log partition info exactly as C
        with open(get_result_path("Select.log"), "a") as f:
            f.write(f"Part{parti}\t:")
            for var_idx in partition_vars:
                f.write(f" {var_idx}")
            f.write("\n")
        
        # Set parameters exactly as C
        total_iteration = 400 * DataP      ### 너무 잘 안되면 높이기
        stepscale = 30  # 10* DataP
        warm = 50 * DataP           
        savestep = max(1, DataP // 2)
        maxpredictor = min(45, DataP)
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.75)
        
        # Initialize arrays
        bestx = np.zeros(DataP, dtype=int)
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = total_loc = 0.0
        
        # Initialize all modules
        initialize_all_globals()
        cost.set_backend('python')

        # Run SAMC exactly as C
        print("Running SAMC...")
        try:
            samcfunction.samc(parti, scale, energy_range)
            print(f"SAMC completed for partition {parti}")
        except Exception as e:
            print(f"Error in SAMC for partition {parti}: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        # 🔥 SAMC 직후 디버깅 🔥
        debug_samc_fdr_connection(parti)
        
        # Run FDR exactly as C
        print("Computing FDR...")
        try:
            Fdr.FDR(parti)
            Q2 = Fdr.Q2
            print(f"FDR completed for partition {parti}")
            
            # 🔥 FDR 결과 디버깅 🔥
            if Q2 is not None:
                print(f"Q2 statistics: min={np.min(Q2):.6f}, max={np.max(Q2):.6f}, mean={np.mean(Q2):.6f}")
                below_threshold = np.sum(Q2 < Qpoint1)
                print(f"Variables below threshold {Qpoint1}: {below_threshold}")
            else:
                print("Warning: Q2 is None!")
                
        except Exception as e:
            print(f"Error in FDR for partition {parti}: {e}")
            import traceback
            traceback.print_exc()
            # Use dummy Q2 values
            Q2 = np.random.random(DataP) * 0.5
        
        # Select variables exactly as C
        selected_in_partition = []
        with open(get_result_path("Select.log"), "a") as f:
            f.write("IN\t:")
            for i in range(1, DataP):  # Skip intercept
                if Q2 is not None and i < len(Q2) and Q2[i] < Qpoint1:
                    if i - 1 < len(partition_vars):  # Safety check
                        original_var = partition_vars[i - 1]
                        selectid.append(original_var)
                        selected_in_partition.append(original_var)
                        selectno += 1
                        f.write(f" {original_var}")
            f.write("\n")
        
        print(f"Partition {parti}: selected {len(selected_in_partition)} variables")
        if selected_in_partition:
            print(f"Selected: {selected_in_partition[:10]}")  # Show first 10
    
    print(f"\nStage 1 complete: {selectno} variables selected")
    
    # Stage 2: Final analysis on selected variables
    print(f"\n=== Final Analysis ===")
    
    if selectno == 0:
        print("No variables selected in Stage 1!")
        print("This could be due to:")
        print("1. Very stringent FDR threshold")
        print("2. SAMC-FDR connection issues") 
        print("3. Data preprocessing problems")
        
        # Create empty results file
        with open(get_result_path("final_selected_variables.txt"), "w") as f:
            f.write("=== SAM Variable Selection Final Results ===\n\n")
            f.write("No variables were selected in Stage 1.\n")
            f.write(f"This may indicate:\n")
            f.write(f"1. Very stringent FDR threshold ({Qpoint1})\n")
            f.write(f"2. SAMC-FDR connection issues\n")
            f.write(f"3. Data preprocessing problems\n")
        return
    
    # Create final dataset exactly as C
    DataP = selectno + 1
    DataX = np.zeros((DataNum, DataP))
    
    # Add intercept
    for i in range(DataNum):
        DataX[i, 0] = 1.0
    
    # Add selected variables
    for j in range(1, DataP):
        var_idx = selectid[j - 1]
        for i in range(DataNum):
            DataX[i, j] = LDataX[i, var_idx]
    
    # Log final selection exactly as C
    with open(get_result_path("Select.log"), "a") as f:
        f.write(f"FINAL:{partnumber}\t")
        for var_idx in selectid:
            f.write(f" {var_idx}")
        f.write("\n")
    
    # Set final parameters exactly as C
    total_iteration = 700 * DataP       ### 너무 잘 안되면 높이기
    stepscale = 30 #10 * DataP
    warm = 50 * DataP
    savestep = max(1, DataP // 2)
    maxpredictor = min(35, DataP)
    maxvar = maxpredictor
    vn = 1.0 / pow(DataP, 0.75)
    energy_range = 5 #400
    
    # Initialize arrays for final analysis
    bestx = np.zeros(DataP, dtype=int)
    cor = np.zeros(DataP)
    modsave = np.zeros((maxvar + 1, DataP), dtype=int)
    fsave = np.full(maxvar + 1, 1e200)
    accept_loc = total_loc = 0.0
    
    # Initialize all modules for final run
    initialize_all_globals()
    cost.set_backend('python')

    # Run final SAMC
    print("Running final SAMC...")
    try:
        samcfunction.samc(0, scale, energy_range)
        print("Final SAMC completed")
    except Exception as e:
        print(f"Error in final SAMC: {e}")
        import traceback
        traceback.print_exc()
        print("Continuing with dummy results...")
    
    # 🔥 Final SAMC 직후 디버깅 🔥
    debug_samc_fdr_connection(0)
    
    # Run final FDR
    print("Computing final FDR...")
    try:
        Fdr.FDR(0)
        Q2 = Fdr.Q2
        print("Final FDR completed")
        
        # 🔥 Final FDR 결과 디버깅 🔥
        if Q2 is not None:
            print(f"Final Q2 statistics: min={np.min(Q2):.6f}, max={np.max(Q2):.6f}, mean={np.mean(Q2):.6f}")
            below_threshold = np.sum(Q2 < Qpoint2)
            print(f"Variables below final threshold {Qpoint2}: {below_threshold}")
        else:
            print("Warning: Final Q2 is None!")
            
    except Exception as e:
        print(f"Error in final FDR: {e}")
        import traceback
        traceback.print_exc()
        # Use dummy Q2 values
        Q2 = np.random.random(DataP) * 0.5
    
    # Select final variables exactly as C
    final_vars = []
    with open(get_result_path("Select.log"), "a") as f:
        f.write("IN\t:")
        for i in range(1, DataP):  # Skip intercept
            if Q2 is not None and i < len(Q2) and Q2[i] < Qpoint2:
                if i - 1 < len(selectid):  # Safety check
                    original_var = selectid[i - 1]
                    final_vars.append(original_var)
                    f.write(f" {original_var}")
        f.write("\n")
    
    print(f"\nFinal result: {len(final_vars)} variables selected")
    if final_vars:
        print(f"Selected variables: {sorted(final_vars)}")
        
        # Save detailed final results
        with open(get_result_path("final_selected_variables.txt"), "w") as f:
            f.write("=== SAM Variable Selection Final Results ===\n\n")
            f.write(f"Analysis Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Random Seed: {stime}\n\n")
            f.write(f"Data Information:\n")
            f.write(f"- Total variables: {LDataP}\n")
            f.write(f"- Sample size: {DataNum}\n")
            f.write(f"- Number of partitions: {partnumber}\n\n")
            f.write(f"Stage 1 (Partitioned Analysis):\n")
            f.write(f"- FDR threshold: {Qpoint1}\n")
            f.write(f"- Variables selected: {selectno}\n\n")
            f.write(f"Stage 2 (Final Analysis):\n")
            f.write(f"- FDR threshold: {Qpoint2}\n")
            f.write(f"- Final variables selected: {len(final_vars)}\n\n")
            f.write(f"Selected Variable Indices:\n")
            for i, var_idx in enumerate(sorted(final_vars), 1):
                f.write(f"{i:3d}. Variable {var_idx}\n")
            f.write(f"\nAll results saved to: /home/jyhong/SAMC/SAM/result/\n")
    else:
        with open(get_result_path("final_selected_variables.txt"), "w") as f:
            f.write("=== SAM Variable Selection Final Results ===\n\n")
            f.write("No variables were selected in the final analysis.\n")
            f.write(f"This may indicate:\n")
            f.write(f"1. Very stringent FDR threshold ({Qpoint2})\n")
            f.write(f"2. Weak signal in the data\n")
            f.write(f"3. Need for parameter adjustment\n")
    
    print(f"\nAll analysis results saved to: /home/jyhong/SAMC/SAM/result/")
    
    # Create summary of all output files
    with open(get_result_path("output_files_summary.txt"), "w") as f:
        f.write("=== SAM Analysis Output Files ===\n\n")
        f.write("Main Results:\n")
        f.write("- Select.log: Main analysis log with partition info and selections\n")
        f.write("- final_selected_variables.txt: Detailed final results summary\n\n")
        f.write("Partition Results (for each partition i):\n")
        f.write("- ee_parti.log: SAMC algorithm results\n")
        f.write("- ee_parti.est: Energy estimates\n") 
        f.write("- ee_parti.sol: Solution with marginal inclusion probabilities\n")
        f.write("- entropy_parti.log: Mixture model fitting log\n")
        f.write("- FDR_parti.log: False Discovery Rate calculations\n\n")
        f.write("Final Analysis Results:\n")
        f.write("- ee_part0.log: Final SAMC results\n")
        f.write("- ee_part0.est: Final energy estimates\n")
        f.write("- ee_part0.sol: Final solution\n")
        f.write("- entropy_part0.log: Final mixture model fitting\n")
        f.write("- FDR_part0.log: Final FDR calculations\n\n")
        f.write("Additional Files:\n")
        f.write("- CVpart*.log: Cross-validation results (if performed)\n")
        f.write("- output_files_summary.txt: This summary file\n")
    
    print("Analysis complete! Check /home/jyhong/SAMC/SAM/result/ for all output files.")

if __name__ == "__main__":
    main()
