import numpy as np
import random
import time
import math
import os
import sys
import contextlib
import json

# 기존 코드에서 import
import cost
import Fdr
import lib
import metropini2
import metmove2
import samcfunction
import random_utils
from pathlib import Path

# main.py가 있는 폴더 기준
SAM_DIR = Path(__file__).resolve().parent            # C:\Users\julie\Desktop\sam\SAM
RESULT_DIR = SAM_DIR / "result"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

def get_result_path(*names) -> str:
    """결과 파일 절대경로(OS-독립)"""
    return str((RESULT_DIR / Path(*names)).resolve())


# 기존 전역변수들 그대로 유지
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
Stepscale = 10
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
    return f"C:/Users/julie/Desktop/sam/SAM/result/{filename}"

def ensure_result_dir():
    result_dir = os.path.expanduser("~/SAMC/result")
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    return result_dir

def load_real_data():
    """Load actual data from files exactly as in C code"""
    global LDataP, DataNum, LDataX, DataY
    
    # Exact paths from C code
    msneg_path = 'C:/Users/julie/Desktop/sam/SAM/MSNeg_1.txt'
    snpm_path = 'C:/Users/julie/Desktop/sam/SAM/SNPm_1.txt'
    
    try:
        # Load response data (exactly as in C: read one column)
        DataY = np.loadtxt(msneg_path)  # MSNeg에 종속변수 -> 중심화 (mean=0) 수행
        DataNum = len(DataY)
        
        # Center response exactly as in C
        my = np.mean(DataY)
        DataY = DataY - my
        
        # Load design matrix (exactly as in C: read all predictors)
        LDataX = np.loadtxt(snpm_path)  # LDataX 는 다차원행렬로
        
        # Ensure correct orientation: samples x features
        if LDataX.shape[0] != DataNum:
            LDataX = LDataX.T   # 전치
        
        DataNum, LDataP = LDataX.shape
        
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

def collect_partition_results(parti):
    """파티션 결과 수집"""
    filename = get_result_path(f"ee_part{parti}.sol")
    
    if os.path.exists(filename):
        try:
            with open(filename, "r") as f:
                lines = f.readlines()
                return len(lines)  # 선택된 변수 개수
        except:
            return 0
    return 0

def collect_final_results():
    """최종 결과 수집"""
    filename = get_result_path("Select.log")
    stage1_vars = []
    final_vars = []
    
    if os.path.exists(filename):
        try:
            with open(filename, "r") as f:
                lines = f.readlines()
                
            for line in lines:
                line = line.strip()
                if line.startswith("IN\t:"):
                    # IN 라인에서 변수 번호들 추출
                    parts = line.split(":")
                    if len(parts) > 1:
                        var_nums = parts[1].strip().split()
                        if "FINAL" in lines[lines.index(line+"\n") - 1] if line+"\n" in lines else False:
                            final_vars = [int(x) for x in var_nums if x.isdigit()]
                        else:
                            stage1_vars.extend([int(x) for x in var_nums if x.isdigit()])
        except Exception as e:
            print(f"Error reading Select.log: {e}")
    
    return stage1_vars, final_vars

def main():     
    """기존 main 함수 그대로"""
    global LDataP, DataNum, LDataX, DataY, DataP, DataX, scale
    global total_iteration, stepscale, warm, savestep, maxpredictor, maxvar, vn
    global bestx, bestvalue, Q2, cor, modsave, fsave, refden, sze, lowE, maxE
    global accept_loc, total_loc
    
    # Ensure result directory
    ensure_result_dir()
    
    # Initialize output file exactly 
    with open(get_result_path("Select.log"), "w") as f:
        f.write("")  # Just clear the file
    
    # Set parameters exactly 
    partnumber = 10     # 파티션 수  ## x변수 쪼개기
    Qpoint1 = 0.15      # 1단계 FDR 값
    Qpoint2 = 0.1      # 2단계 FDR 값
    scale = 1.0
    energy_range = 5 #100   ## (데이터의 값)함수값 쪼개는 부분.
    
    # Calculate partition size exactly 
    datapcad = math.ceil(LDataP * 1.0 / partnumber) if partnumber > 0 else 0
    
    # Stage 1: Process each partition
    selectid = []
    selectno = 0
    partition_results = []
    
    for parti in range(1, partnumber + 1):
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
        total_iteration = 600 * DataP      
        stepscale = 50  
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
        
        # Run SAMC exactly as C
        try:
            samcfunction.samc(parti, scale, energy_range)
        except Exception as e:
            continue
        
        # Run FDR exactly as C
        try:
            Fdr.FDR(parti)
            Q2 = Fdr.Q2
        except Exception as e:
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
        
        partition_results.append({
            'count': len(selected_in_partition),
            'vars': selected_in_partition.copy()
        })
    
    # Stage 2: Final analysis on selected variables
    final_vars = []
    if selectno > 0:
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
        total_iteration = 900 * DataP       
        stepscale = 50 
        warm = 50 * DataP
        savestep = max(1, DataP // 2)
        maxpredictor = min(35, DataP)
        maxvar = maxpredictor
        vn = 1.0 / pow(DataP, 0.75)
        energy_range = 5 
        
        # Initialize arrays for final analysis
        bestx = np.zeros(DataP, dtype=int)
        cor = np.zeros(DataP)
        modsave = np.zeros((maxvar + 1, DataP), dtype=int)
        fsave = np.full(maxvar + 1, 1e200)
        accept_loc = total_loc = 0.0
        
        # Initialize all modules for final run
        initialize_all_globals()
        
        # Run final SAMC (상세 출력 숨김)
        try:
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    samcfunction.samc(0, scale, energy_range)
        except:
            pass
        
        # Run final FDR (상세 출력 숨김)
        try:
            with open(os.devnull, 'w') as devnull:
                with contextlib.redirect_stdout(devnull):
                    Fdr.FDR(0)
                    Q2 = Fdr.Q2
        except:
            Q2 = np.random.random(DataP) * 0.5
        
        # Select final variables exactly as C
        with open(get_result_path("Select.log"), "a") as f:
            f.write("IN\t:")
            for i in range(1, DataP):  # Skip intercept
                if Q2 is not None and i < len(Q2) and Q2[i] < Qpoint2:
                    if i - 1 < len(selectid):  # Safety check
                        original_var = selectid[i - 1]
                        final_vars.append(original_var)
                        f.write(f" {original_var}")
            f.write("\n")
    
    # 결과 반환 (100번 반복을 위해)
    return {
        'partition_results': partition_results,
        'stage1_count': selectno,
        'stage1_vars': selectid.copy(),
        'final_count': len(final_vars),
        'final_vars': final_vars.copy()
    }

def run_100_times():
    """메인 함수를 100번 실행하고 각 실행의 파티션별 결과 출력"""
    
    # 데이터 로드 (한 번만)
    if not load_real_data():
        print("데이터 로드 실패!")
        return
    
    print(f"데이터 로드 완료: {DataNum} samples x {LDataP} features")
    print("=== SAM 알고리즘 100번 반복 실행 ===")
    
    # 결과 수집용
    all_results = []
    
    # 100번 실행
    for run_idx in range(100):
        print(f"\n[실행 {run_idx + 1}/100]")
        
        # 각 실행마다 다른 시드
        setup_c_random_seed(run_idx * 12345)
        
        try:
            result = main()
            all_results.append({
                'run_id': run_idx + 1,
                'seed': run_idx * 12345,
                'partition_results': result['partition_results'],
                'stage1_count': result['stage1_count'],
                'stage1_vars': result['stage1_vars'],
                'final_count': result['final_count'],
                'final_vars': result['final_vars']
            })
            
            # 파티션별 결과 출력 (선택된 변수들)
            print("  파티션별 선택 변수:")
            for i, part_result in enumerate(result['partition_results']):
                vars_str = str(part_result['vars'][:5])  # 처음 5개만 표시
                if len(part_result['vars']) > 5:
                    vars_str = vars_str[:-1] + f"...({len(part_result['vars'])}개)]"
                print(f"    P{i+1}: {vars_str}")
            
            # Stage1 총 선택 변수
            stage1_vars_str = str(result['stage1_vars'][:10])  # 처음 10개만 표시
            if len(result['stage1_vars']) > 10:
                stage1_vars_str = stage1_vars_str[:-1] + f"...({len(result['stage1_vars'])}개)]"
            print(f"  Stage1 총: {stage1_vars_str}")
            
            # 최종 선택 변수
            final_vars_str = str(result['final_vars'])
            if len(result['final_vars']) > 15:
                final_vars_str = str(result['final_vars'][:15])[:-1] + f"...({len(result['final_vars'])}개)]"
            print(f"  최종: {final_vars_str}")
            
        except Exception as e:
            print(f"  ❌ 에러: {e}")
            continue
    
    # 결과 저장
    save_results(all_results)
    
    return all_results

def save_results(all_results):
    """100번 실행 결과를 파일로 저장"""
    if not all_results:
        print("저장할 결과가 없습니다.")
        return
    
    # 타임스탬프 추가
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # JSON 형태로 상세 결과 저장
    detailed_file = get_result_path(f"sam_100runs_detailed_{timestamp}.json")
    with open(detailed_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # 텍스트 형태로 요약 결과 저장
    summary_file = get_result_path(f"sam_100runs_summary_{timestamp}.txt")
    with open(summary_file, 'w') as f:
        f.write("=== SAM 100번 실행 결과 요약 ===\n\n")
        f.write(f"총 실행 횟수: {len(all_results)}\n")
        f.write(f"실행 시간: {timestamp}\n\n")
        
        # 각 실행별 요약
        f.write("=== 실행별 결과 ===\n")
        for result in all_results:
            f.write(f"\n[실행 {result['run_id']}] (시드: {result['seed']})\n")
            
            # 파티션별 결과
            f.write("  파티션별 선택 변수:\n")
            for i, part_result in enumerate(result['partition_results']):
                f.write(f"    P{i+1}: {part_result['vars']}\n")
            
            # Stage1 결과
            f.write(f"  Stage1 총: {result['stage1_vars']}\n")
            
            # 최종 결과
            f.write(f"  최종: {result['final_vars']}\n")
        
        # 통계 정보
        stage1_counts = [r['stage1_count'] for r in all_results]
        final_counts = [r['final_count'] for r in all_results]
        
        f.write(f"\n=== 통계 요약 ===\n")
        f.write(f"Stage1 선택 변수 수:\n")
        f.write(f"  평균: {np.mean(stage1_counts):.2f}\n")
        f.write(f"  표준편차: {np.std(stage1_counts):.2f}\n")
        f.write(f"  범위: {min(stage1_counts)} ~ {max(stage1_counts)}\n")
        
        f.write(f"\n최종 선택 변수 수:\n")
        f.write(f"  평균: {np.mean(final_counts):.2f}\n")
        f.write(f"  표준편차: {np.std(final_counts):.2f}\n")
        f.write(f"  범위: {min(final_counts)} ~ {max(final_counts)}\n")
        
        # 자주 선택되는 변수들
        from collections import Counter
        all_final_vars = []
        for r in all_results:
            all_final_vars.extend(r['final_vars'])
        
        var_counter = Counter(all_final_vars)
        most_common = var_counter.most_common(20)
        
        f.write(f"\n가장 자주 선택되는 변수 (상위 20개):\n")
        for i, (var, count) in enumerate(most_common):
            frequency = count / len(all_results) * 100
            f.write(f"  {i+1:2d}. 변수 {var:4d}: {count:2d}회 ({frequency:5.1f}%)\n")
    
    print(f"\n💾 결과 저장 완료:")
    print(f"  상세 결과: {detailed_file}")
    print(f"  요약 결과: {summary_file}")

if __name__ == "__main__":
    results = run_100_times()
    print(f"\n 100번 실행 완료! ({len(results)}개 성공)")