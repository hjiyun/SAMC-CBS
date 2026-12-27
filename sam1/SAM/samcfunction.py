import numpy as np
import random
import math
import time
from lib import indexx, gasdev
import cost as cost_mod
#from cost_torch import compute_cost_torch as cost
import metropini2
import os
import metmove2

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
rho = 1.0
besty = None   # samc() 실행 후: 원래 변수 순서로 되돌린 최적 모형 (C의 besty)


def _sync_shared_state():
    """C 원본의 static 전역은 모든 .c 파일이 하나를 공유한다.
    Python에서는 모듈마다 사본이 따로 생기므로, samc()가 만든 배열과 값을
    metmove2 / metropini2 에 직접 걸어 준다."""
    for m in (metmove2, metropini2):
        m.DataP = DataP
        m.maxpredictor = maxpredictor
        m.bestx = bestx
        m.bestvalue = bestvalue
        m.cor = cor
    metmove2.maxvar = maxvar
    metmove2.modsave = modsave
    metmove2.fsave = fsave
    metmove2.refden = refden
    metmove2.sze = sze
    metmove2.lowE = lowE
    metmove2.maxE = maxE
    metmove2.scale = scale
    metmove2.accept_loc = accept_loc
    metmove2.total_loc = total_loc


def samc(fname, SCALE, energy):
    """samc() 본체를 부르고, 끝나면 cost 모듈의 DataX를 원래대로 돌려놓는다.

    C 원본은 전역 DataX의 열을 정렬된 순서로 덮어쓴다. 여기서는 호출한 쪽의
    행렬을 건드리지 않도록 정렬된 사본을 cost 모듈에만 걸었다가 되돌린다."""
    orig_cost_X = cost_mod.DataX
    try:
        return _samc_impl(fname, SCALE, energy)
    finally:
        cost_mod.DataX = orig_cost_X


def _samc_impl(fname, SCALE, energy):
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
    global accept_loc, total_loc, cor, sze, lowE, maxE, scale, rho, besty
    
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
    
    # 변수 i를 하나씩 선택했을 때의 cost를 구해서, 좋은 변수일수록 높은 확률을 줌
    for i in range(1, DataP):
        temp_x = np.zeros(DataP, dtype=int) # 선택된 변수 집합을 나타내는 이진 벡터
        temp_x[0] = temp_x[i] = 1  # intercept + i번째 변수만 선택
        fx[i] = cost_mod.cost(temp_x)
        ## 각 변수 i를 단독으로 포함시켜 봤을 때의 cost를 계산
        
        # 평균/분산 계산
        # 값이 이상치가 아닌 경우(fx[i] < 1e100)만 누적
        if fx[i] < 1e100:
            sum_energy += fx[i]
            var_energy += fx[i] * fx[i]
            valid_count += 1
        
        # 전체 에너지 범위 기록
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
        # Correlation Weight 계산
        '''cost가 낮을수록 좋은 변수 -> 높은 확률을 주기 위해 지수함수로 변환
        좋은 변수일수록 pw[i]는 음수지만 절댓값이 작음
        pw는 사실상 (음수의) 선택 우선순위 점수 '''
        pw[i] = -1.0 * math.exp(-(fx[i] - min_energy) / (5.0 * math.sqrt(var_energy)) - 0.1)
        if pw[i] > -0.0001:
            pw[i] = -0.0001
    
    if DataP == 2:
        pw[1] = -math.exp(-0.1)
    
    print(f"Energy bounds: lowE = {lowE:.3f}, maxE = {maxE:.3f}")
    print(f"Min energy: {min_energy:.3f}, Max energy: {max_energy:.3f}")
    
    # C: indexx(DataP, pw, indx)  — pw(음수)를 오름차순으로, 즉 cor가 큰 변수부터
    indx = indexx([pw[i] for i in range(DataP)])
    
    # 정렬된 순서대로 correlation 점수를 저장
    for j in range(DataP):
        cor[j] = -1.0 * pw[indx[j]]
    
    # C: DataZ[i][j] = DataX[i][indx[j]] 후 DataX 를 DataZ 로 덮어쓴다.
    # 여기서는 정렬된 사본을 cost 모듈에 걸어 둔다 (끝나면 samc()가 되돌림).
    # 이후 x[j] 는 "정렬된 j번째 열"을 뜻하고, cost 도 같은 순서의 행렬을 읽는다.
    DataZ = np.ascontiguousarray(np.asarray(DataX)[:, indx])
    cost_mod.DataX = DataZ
    
    print(f"Correlation weights calculated and data sorted")
    
    # samc()가 만든 배열·값을 다른 모듈과 공유 (C의 static 전역)
    _sync_shared_state()
    
    # Main SAMC loop
    for Repeat in range(1):  # Original had option for multiple repeats
        
        # Initialize starting model
        x.fill(0)
        temp_y = list(range(DataP))
        sum_cor = sum(cor)
        temp_mar = cor.copy()
        
        # Select initial variables based on correlation weights
        # SAMC에 들어가기 전, 모델을 Metropolis 방식으로 안정화 (초기 에너지가 너무 높거나, 극단적일 경우 방지)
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
        
        fvalue = cost_mod.cost(x)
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
        # 워밍업에서 바뀐 lowE / maxE / bestvalue 를 metmove2 와 맞춘다
        metmove2.lowE = lowE
        metmove2.maxE = maxE
        metmove2.bestvalue = bestvalue
        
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
        metmove2.accept_loc = metmove2.total_loc = 0.1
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
            # (C 원본에서 lowE 재조정(WARN) 블록은 주석 처리되어 있다.
            #  히스토그램 초기화는 루프 진입 전에 한 번만 한다.)
            # Set learning rate
            if iteration <= stepscale:
                delta = rho
            else:
                delta = rho * stepscale / iteration
            
            # Perform SAMC move
            # wei: 이동에 따른 가중치 변화량 → 마진 확률 계산에 사용됨
            # 새로운 모델(x)로 이동하고 cost(fvalue) 업데이트
            wei = 0.0
            x, fvalue, dim, wei = metmove2.metmove(x, fvalue, hist, delta, wei, dim)
            # metmove 가 갱신한 값을 되읽는다 (C에서는 같은 전역)
            bestvalue = metmove2.bestvalue
            accept_loc = metmove2.accept_loc
            total_loc = metmove2.total_loc
            
            # Progress reporting
            # 마진 확률(mar): 각 변수가 선택된 빈도 × 가중치
            # 모델 사이즈 확률(model): 크기별 모델 빈도 × 가중치
            if iteration % max(100, (warm + total_iteration) // 20) == 0:
                acceptance_rate = accept_loc / (accept_loc + total_loc)
                '''print(f"Iteration {iteration}: delta={delta:.6f}, "
                        f"best={bestvalue:.3f}, current={fvalue:.3f}, "
                        f"dim={dim}, accept_rate={acceptance_rate:.3f}")'''
            
            # Collect samples after warm-up
            if iteration > warm:
                w = math.exp(wei)
                totalweight += w
                for j in range(DataP):
                    mar[j] += x[j] * w
                model[dim] += w
            elif iteration == warm:
                # Normalize histogram weights
                max_weight = hist[0, 1]
                for i in range(1, grid + 1):
                    if hist[i, 1] > max_weight:
                        max_weight = hist[i, 1]
                
                for i in range(grid + 1):
                    hist[i, 1] = hist[i, 1] - max_weight + 5.0
        
        # Process results
        if totalweight > 0:
            for i in range(DataP):
                mar[i] /= totalweight
            for i in range(maxpredictor + 1):
                model[i] /= totalweight
        
        # Convert back to original variable indices
        for i in range(DataP):
            mary[indx[i]] = mar[i]
        
        for i in range(DataP):
            besty[indx[i]] = bestx[i]
        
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
    
    return 0

DEFAULT_RESULT_DIR = "C:/Users/julie/Desktop/sam/result"

def _out(name: str) -> str:
    """
    결과 파일 경로 생성 헬퍼.
    - main이 get_result_path를 주입해줬으면 그걸 사용
    - 아니면 SAM_RESULT_DIR 환경변수 → DEFAULT_RESULT_DIR 순서로 사용
    """
    f = globals().get("get_result_path", None)
    if callable(f):
        try:
            return f(name)
        except Exception:
            pass  # 주입 함수가 실패하면 폴백

    base = os.environ.get("SAM_RESULT_DIR", DEFAULT_RESULT_DIR)
    os.makedirs(base, exist_ok=True)
    return os.path.join(base, name)

def save_results(fname, hist, mar, mary, besty, model, fsave, modsave, indx):
    # 1) .log
    filename = _out(f"ee_part{fname}.log")
    with open(filename, "w") as f:
        f.write(f"SAMC Results for part {fname}\n")
        f.write(f"Mutation rate = {accept_loc / (accept_loc + total_loc):.6f}\n")
        for i in range(1, maxpredictor + 1):
            f.write(f"{i:2d} {model[i]:.6f}\n")
        f.write("\n")
        f.write(f"Best value = {bestvalue:.6f}\n")
        for i in range(DataP):
            if besty[i] == 1:
                f.write(f" {i}")
        f.write("\n")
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

    # 2) .est
    filename = _out(f"ee_part{fname}.est")
    with open(filename, "w") as f:
        f.write(f"Energy estimates for part {fname}\n")
        for i in range(len(hist)):
            hist[i, 3] = math.exp(hist[i, 1])
            f.write(f"{i:5d}  {hist[i, 0]:10.6f}  {hist[i, 3]:10.6f}  "
                    f"{hist[i, 2]:10.6f}  {hist[i, 1]:g}\n")
        f.write("\n")

    # 3) .sol  (하드코딩 경로 제거)
    filename = _out(f"ee_part{fname}.sol")
    with open(filename, "w") as f:
        for i in range(DataP):
            f.write(f"{i+1:5d}  {besty[i]:d}  {mary[i]:.6g}\n")
        f.write("\n")

    # (선택) 조용히 하고 싶으시면 아래 출력은 주석 처리하거나 토글로
    if os.environ.get("SAMC_VERBOSE") == "1":
        print(f"SAMC results saved to {filename}")
        print(f"Sample marginal probabilities: {mary[:5]}")
