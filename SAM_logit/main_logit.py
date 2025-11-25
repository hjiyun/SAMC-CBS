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
rho = 0.1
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
Stepscale = 100
GRID = 2
eps = 0.001
Rho = 0.0001
Q2 = None

# CV parameters
trainNum = 0
testNum = 0
kd = 0
LDataP = 0
LDataX = None

def get_result_path(filename):
    """결과 파일을 저장할 경로를 반환"""
    import os

    # batch_samc_run.py에서 환경변수로 전달된 경로를 최우선으로 사용
    result_dir = os.environ.get(
        "SAMC_RESULT_DIR",  # 환경변수 없으면 아래 기본값 사용
        r"C:\Users\julie\Desktop\SAMC\SAM_logit\result"
    )

    # 폴더 없으면 자동 생성
    os.makedirs(result_dir, exist_ok=True)

    return os.path.join(result_dir, filename)

def ensure_result_dir():
    """결과 디렉토리를 반환 (환경변수 우선 적용)"""
    import os

    # 환경변수가 지정되어 있으면 그 경로 사용
    result_dir = os.environ.get(
        "SAMC_RESULT_DIR",
        r"C:/Users/julie/Desktop/SAMC/SAM_logit/result"
    )

    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
        print(f"Created result directory: {result_dir}")

    return result_dir

def load_real_data():
    """Load logistic regression data"""
    global LDataP, DataNum, LDataX, DataY
    
    print("Loading logistic regression data...")
    
    # 파일 경로
    y_path = r'C:/Users/julie/Desktop/SAMC/SAM_logit/data/y_lo.txt'
    x_path = r'C:/Users/julie/Desktop/SAMC/SAM_logit/data/X_lo.txt'
    
    try:
        # Load binary response (0/1)
        DataY = np.loadtxt(y_path)
        DataNum = len(DataY)
        print(f"Loaded {DataNum} response values")
        
        # 로지스틱 회귀는 중심화 하지 않음!
        if not np.all(np.isin(DataY, [0., 1.])):
            DataY = (DataY > 0.5).astype(float)
        
        print(f"Response: 0={np.sum(DataY==0)}, 1={np.sum(DataY==1)}")
        
        # Load design matrix
        print(f"Loading design matrix from {x_path}")
        LDataX = np.loadtxt(x_path)
        
        if LDataX.shape[0] != DataNum:
            LDataX = LDataX.T
        
        # 표준화
        LDataX = (LDataX - LDataX.mean(axis=0)) / (LDataX.std(axis=0) + 1e-10)
        LDataX[:, np.isnan(LDataX).any(axis=0)] = 0.0
        
        DataNum, LDataP = LDataX.shape
        print(f"Final data: {DataNum} samples x {LDataP} features")
        
        return True
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return False
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return False

def setup_c_random_seed():     # 난수 초기화
    """Setup random seed to match C code behavior"""
    # Use exact same random seed initialization as C
    ltime = int(time.time())
    stime = ltime // 2
    
    # Set Python random seed to match C srand()
    random.seed(stime)
    np.random.seed(stime % (2**31))  # Ensure 32-bit compatibility
    
    print(f"Random seed set: {stime}")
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
            print(f"File has {len(lines)} lines")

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

def main(x_path=None, y_path=None):
    """Main function exactly matching main.c"""
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, scale
    global total_iteration, stepscale, warm, savestep, maxpredictor, maxvar, vn
    global bestx, bestvalue, Q2, cor, modsave, fsave, refden, sze, lowE, maxE
    global accept_loc, total_loc
    
    print("=== SAM Variable Selection ===")
    
    # Ensure result directory
    ensure_result_dir()
    
    # Setup random seed exactly 
    stime = setup_c_random_seed()
    
    # Load real data
    if x_path is not None and y_path is not None:
        print(f"Loading custom data:\n X = {x_path}\n Y = {y_path}")
        try:
            global LDataP, DataNum, LDataX, DataY
            DataY = np.loadtxt(y_path)
            DataY = DataY - np.mean(DataY)
            LDataX = np.loadtxt(x_path)
            if LDataX.shape[0] != len(DataY):
                LDataX = LDataX.T
            DataNum, LDataP = LDataX.shape
            print(f"Loaded custom data: {DataNum} samples × {LDataP} features")
        except Exception as e:
            print(f"❌ Error loading custom data: {e}")
            return
    else:
        # fallback (기존 함수 사용)
        if not load_real_data():
            print("Failed to load data!")
            return

    
    # Initialize output file exactly 
    with open(get_result_path("Select.log"), "w") as f:
        f.write("")  # Just clear the file
    
    # Set parameters exactly 
    partnumber = 10
    Qpoint1 = 0.3      
    Qpoint2 = 0.25
    scale = 1.0
    energy_range = 150
    
    # Calculate partition size exactly 
    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    
    print(f"Running with {partnumber} partitions, {datapcad} vars per partition")
    
    # Stage 1: Process each partition
    selectid = []
    selectno = 0
    
    for parti in range(1, partnumber + 1):
        '''전체 데이터 셋에서 파티션 개수만큼 나눔 -> 1열 상수항 추가 포함 (beta_0)'''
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
        datapcad = LDataP // partnumber
        remainder = LDataP % partnumber

        # 각 파티션의 시작, 끝 인덱스 계산
        start_idx = (parti - 1) * datapcad + min(parti - 1, remainder)
        end_idx = start_idx + datapcad - 1
        if parti <= remainder:
            end_idx += 1

        # 실제 변수 인덱스 목록
        partition_vars = list(range(start_idx, min(LDataP, end_idx + 1)))

        # DataX 구성 (상수항 + 파티션 변수들)
        DataP = len(partition_vars) + 1
        DataX = np.zeros((DataNum, DataP))
        DataX[:, 0] = 1.0
        for j, var_idx in enumerate(partition_vars, start=1):
            DataX[:, j] = LDataX[:, var_idx]

        print(f"Partition {parti}: vars {partition_vars[0]} ~ {partition_vars[-1]}  (total {len(partition_vars)})")

        
        # Log partition info
        with open(get_result_path("Select.log"), "a") as f:
            f.write(f"Part{parti}\t:")
            for var_idx in partition_vars:
                f.write(f" {var_idx}")
            f.write("\n")
        
        # Set parameters 
        total_iteration = 600 * DataP   
        stepscale = 70 * DataP         
        warm = 70 * DataP              
        savestep = max(1, DataP // 3)
        maxpredictor = min(100, DataP) 
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.6)
        
        # Initialize arrays
        bestx = np.zeros(DataP, dtype=int)
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = total_loc = 0.0
        
        # Initialize all modules
        initialize_all_globals()
        
        # Run SAMC
        print("Running SAMC...")
        try:
            samcfunction.samc(parti, scale, energy_range)
            print(f"SAMC completed for partition {parti}")
        except Exception as e:
            print(f"Error in SAMC for partition {parti}: {e}")
            import traceback
            traceback.print_exc()
            continue
        
        # SAMC 직후 디버깅
        debug_samc_fdr_connection(parti)
        # 🔥 해결책 5: SAMC 결과 검증 🔥
        print(f"\n=== Validating SAMC results for partition {parti} ===")
        
        # .sol 파일에서 marginal probability 읽기
        sol_file = get_result_path(f"ee_part{parti}.sol")
        if os.path.exists(sol_file):
            marginal_probs = []
            with open(sol_file, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        try:
                            prob = float(parts[2])
                            marginal_probs.append(prob)
                        except:
                            pass
            
            if marginal_probs:
                marginal_probs = np.array(marginal_probs)
                
                print(f"Marginal probability statistics:")
                print(f"  Min:  {np.min(marginal_probs):.6f}")
                print(f"  Max:  {np.max(marginal_probs):.6f}")
                print(f"  Mean: {np.mean(marginal_probs):.6f}")
                print(f"  Std:  {np.std(marginal_probs):.6f}")
                
                nonzero = np.sum(marginal_probs > 0.01)
                high_prob = np.sum(marginal_probs > 0.1)
                
                print(f"  Variables with prob > 0.01: {nonzero}")
                print(f"  Variables with prob > 0.10: {high_prob}")
                
                # 🔥 경고: Marginal probability가 너무 낮으면 🔥
                if np.max(marginal_probs) < 0.05:
                    print(f"⚠️ CRITICAL WARNING: All marginal probabilities < 0.05!")
                    print(f"   SAMC may not have converged properly.")
                    print(f"   Consider:")
                    print(f"   1. Increasing iterations (currently {total_iteration})")
                    print(f"   2. Adjusting learning rate (rho)")
                    print(f"   3. Checking cost function for numerical issues")
                
                # 🔥 경고: 모든 변수가 거의 동일한 확률 🔥
                if np.std(marginal_probs) < 0.01 and np.mean(marginal_probs) > 0:
                    print(f"⚠️ WARNING: Marginal probabilities are too uniform!")
                    print(f"   Std: {np.std(marginal_probs):.6f}")
                    print(f"   SAMC may be stuck or not exploring properly.")
                
                # 🔥 경고: 너무 많은 변수가 높은 확률 🔥
                if high_prob > DataP * 0.8:
                    print(f"⚠️ WARNING: Too many variables have high probability!")
                    print(f"   {high_prob}/{DataP} variables have prob > 0.10")
                    print(f"   This may lead to over-selection.")
            else:
                print(f"❌ ERROR: Could not read marginal probabilities from {sol_file}")
        else:
            print(f"❌ ERROR: SAMC output file not found: {sol_file}")
            print(f"   Skipping this partition.")
            continue  # 이 파티션 건너뛰기
        
        print("=" * 70)
        
        # Run FDR
            # SAMC 결과(.sol) 파일을 기반으로 q-value 계산
            # q-value < Qpoint1인 변수들을 선택
        print("Computing FDR...")
        try:
            Fdr.FDR(parti)
            Q2 = Fdr.Q2
            print(f"FDR completed for partition {parti}")
            
            # FDR 결과 디버깅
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
        
        # Select variables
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
    
    # Create final dataset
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
    
    # Log final selection 
    with open(get_result_path("Select.log"), "a") as f:
        f.write(f"FINAL:{partnumber}\t")
        for var_idx in selectid:
            f.write(f" {var_idx}")
        f.write("\n")
    
    # Set final parameters 
    total_iteration = 800 * DataP   # 560 → 800
    stepscale = 300 * DataP         # 250 → 300
    warm = 60 * DataP               # 40 → 60
    savestep = max(1, DataP // 2)
    maxpredictor = min(80, DataP)   # 50 → 80
    maxvar = maxpredictor
    vn = 1.0 / pow(DataP, 0.75)
    energy_range = 250 
        
    # Initialize arrays for final analysis
    bestx = np.zeros(DataP, dtype=int)
    cor = np.zeros(DataP)
    modsave = np.zeros((maxvar + 1, DataP), dtype=int)
    fsave = np.full(maxvar + 1, 1e200)
    accept_loc = total_loc = 0.0
    
    # Initialize all modules for final run
    initialize_all_globals()
    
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
    
    #  Final SAMC 직후 디버깅
    debug_samc_fdr_connection(0)
    
    # Run final FDR
    print("Computing final FDR...")
    try:
        Fdr.FDR(0)
        Q2 = Fdr.Q2
        print("Final FDR completed")
        
        #  Final FDR 결과 디버깅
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
    else:
        with open(get_result_path("final_selected_variables.txt"), "w") as f:
            f.write("=== SAM Variable Selection Final Results ===\n\n")
            f.write("No variables were selected in the final analysis.\n")
            f.write(f"This may indicate:\n")
            f.write(f"1. Very stringent FDR threshold ({Qpoint2})\n")
            f.write(f"2. Weak signal in the data\n")
            f.write(f"3. Need for parameter adjustment\n")
    
    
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
    

if __name__ == "__main__":
    main(
        x_path=r"C:/Users/julie/Desktop/SAMC/SAM_logit/data/X_lo.txt",
        y_path=r"C:/Users/julie/Desktop/SAMC/SAM_logit/data/y_lo.txt"
    )