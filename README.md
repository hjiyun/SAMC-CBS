# 상관구조를 이용한 초고차원 베이지안 변수선택

> **실행하려면 [`samc_cbs/`](samc_cbs/) 폴더를 사용하세요.** 새 데이터로 바로 돌릴 수 있는 정리된 버전이며, 사용법은 [`samc_cbs/README.md`](samc_cbs/README.md)에 있습니다.
>
> **아래 "결과 요약"의 수치는 버그 수정 전 코드로 얻은 값입니다.** 이후 C 원본과 대조해 이식 버그를 고쳤고([#1](https://github.com/hjiyun/SAMC-CBS/pull/1)), 그 결과 수치가 달라집니다. 수정된 코드로는 아직 다시 계산하지 않았으므로, 아래 표는 현재 코드로 재현되지 않습니다.
>
> `samc_cbs/` 이외의 폴더(`sam1/`, `SAM/`, `SAMcbs/`, `SAM_logit/`, `real/` 등)는 개발 과정의 기록입니다. `sam1/SAM`을 제외한 사본에는 같은 버그가 남아 있습니다. 아래 "알고리즘"과 "재현" 절의 설명도 현재 `samc_cbs/`의 동작과 일부 다릅니다.

표본보다 변수가 수십 배 많은 유전체 데이터에서, MCMC 제안분포가 **변수 간 상관구조를 직접 이용하도록** 설계한 하이브리드 변수선택 알고리즘입니다.

기존 SAMC 기반 Split-and-Merge 알고리즘을 C에서 Python으로 이식한 뒤, 상관 기반 탐색 커널(CBS)을 결합하고 턴 간 선택 빈도 집계 단계를 추가했습니다.

---

## 결과 요약

**시뮬레이션 S1** — n = 100, p = 1,000, 참 신호 10개, 독립 복제 10회 평균
(FSR 오탐률, NSR 미검출률 — 둘 다 낮을수록 우수)

| 방법 | 선택 변수 | 참 신호 검출 | FSR (%) | NSR (%) |
|---|---:|---:|---:|---:|
| SAM 단독 (원논문) | 2.70 | 2.70 | 10.00 | 73.00 |
| CBS 단독 (MAP) | 4.90 | 3.80 | 21.76 | 62.00 |
| LASSO (10-fold CV) | 29.30 | 9.90 | 57.92 | 1.00 |
| Elastic Net (α=0.5) | 42.30 | 10.00 | 73.57 | 0.00 |
| **SAM + CBS 하이브리드** | **11.30** | **10.00** | **10.68** | **0.00** |

참 신호를 하나도 놓치지 않으면서(NSR 0%), 같은 검출률의 Elastic Net 대비 오탐률을 **6.9배** 낮췄습니다.

**턴 간 선택 빈도 집계** — 10,000턴 단일 실행에서 임계값 2.1%~7.8% 구간 전체에서 **FSR 0% · NSR 0%** (참 신호 10개를 오탐 없이 정확히 복원).

![방법별 트레이드오프](figures/fig1_tradeoff.png)

---

## 알고리즘

![구조](figures/fig5_algorithm_diagram.png)

1. **파티션 분할** — 변수 공간을 K개로 분할, 턴마다 경계 ±20% jitter
2. **커널 경쟁** — 파티션마다 SAM · CBS · SSVS를 모두 실행, 사후확률 · PIP · FDR · 교차검증 4개 지표를 사전식 비교해 승자 채택
3. **병합** — 파티션별 승자를 모아 마스터 후보 리스트 구성
4. **2단계 재탐색** — 후보만으로 SAMC 재실행 + 로컬 FDR 추정
5. **빈도 집계** — 턴 간 선택 빈도로 최종 집합 결정 *(본 연구에서 추가한 단계)*

CBS 제안 규칙:

- `add` — 선택된 변수와 **가장 덜 상관된** 변수를 추가 (정보 중복 회피)
- `delete` / `swap` — 선택된 변수 중 **가장 강하게 상관된** 쪽을 제거 (다중공선성 해소)
- SSVS와 혼합: `q(γ'|γ) = φ·q_CBS + (1−φ)·q_SSVS`
- 상관행렬 축소: `R = (1−λ)R₀ + λI`

---

## 저장소 구조

```
sam1/                  주 작업 폴더
├─ CBS/                CBS 제안분포 단독 구현 (C · Python · 노트북)
└─ SAM/                SAM + CBS 하이브리드
   ├─ HybridCBS_1.py   CBS + SSVS 혼합 MCMC 커널
   ├─ sam_cbs7copy.py  2단계 Split-and-Merge + 턴 반복 드라이버
   ├─ samcfunction.py  SAMC 본체 (C 이식)
   ├─ cost.py          음의 로그 사후확률
   ├─ Fdr.py           로컬 FDR 추정
   └─ cbs_logit.py     로지스틱 확장

SAM/ SAM_logit/ SAMcbs/ real/    가우시안 · 로지스틱 실험 갈래
C/ BSR/                          참조 C 구현 및 1차 Python 이식
GSE2990_RAW/                     마이크로어레이 전처리 R 스크립트
figures/                         결과 그림
```

---

## 재현

대용량 데이터는 저장소에서 제외되어 있습니다 (`.gitignore` 참조).

```bash
# 1. 원본 데이터 — GEO에서 GSE2990 CEL 파일 다운로드
#    https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE2990

# 2. 전처리 및 설계행렬 생성 (R)
Rscript GSE2990_RAW/data.R          # RMA → MAD 필터 → 클러스터링
Rscript GSE2990_RAW/logit_data.R    # 로지스틱용 X, y 생성

# 3. 하이브리드 실행 (Python)
python sam1/SAM/sam_cbs7copy.py

# 4. 결과 채점
python sam1/SAM/result_sam+cbs.py
```

**환경** Python 3.10 (numpy, scipy, scikit-learn) · R 4.x (glmnet, affy, caret, igraph)

---

## 출처

`C/`, `BSR/` 의 참조 구현과 알고리즘의 2단계 Split-and-Merge 골격은 아래 논문의 저자 배포 코드에 기반합니다.

> Qifan Song and Faming Liang,
> *A Split-and-Merge Bayesian Variable Selection Approach for Ultra-high Dimensional Regression*

원저자 배포 패키지 자체(`split_merge_BVS_data_code/`)는 저장소에 포함하지 않았습니다.
본 연구의 기여는 **CBS 제안분포 설계 및 구현**, **SAM · CBS · SSVS 경쟁 구조**, **턴 간 선택 빈도 집계**입니다.
