# samc_cbs — SAMC + CBS 하이브리드 변수선택 (실행용)

표본 수보다 변수 수가 훨씬 많은 선형회귀에서, SAMC 기반 Split-and-Merge 변수선택(Song & Liang 2015)과
상관 기반 탐색 CBS(Kwon et al. 2011)를 결합해 변수를 고릅니다.

이 폴더만 있으면 새 데이터로 바로 실험할 수 있습니다. 저장소의 다른 폴더(`sam1/`, `SAM/`, `real/` 등)는
개발 과정의 기록이며 이 폴더와 무관하게 동작합니다.

## 설치

Python 3.10 에서 확인했습니다.

```bash
pip install -r requirements.txt
```

## 빠른 확인

참 신호의 위치를 아는 합성 데이터를 만들어 끝까지 돌려 봅니다 (약 2분).

```bash
python make_example_data.py --out example_data
python run.py --x example_data/X.txt --y example_data/y.txt --out results/example --turns 3 --seed 7
```

`results/example/final_selection.txt` 의 번호를 `example_data/true_signals.txt` 와 비교하면 됩니다.
위 명령 그대로면 참 신호 `30 90 150 210 270` 중 `30 150 210 270` 이 선택됩니다.

## 내 데이터로 실행

```bash
python run.py --x X.txt --y y.txt --out results/exp1 --turns 100 --seed 1
```

### 입력 형식

| 파일 | 내용 |
|---|---|
| `--x` | 표본 n행 × 변수 p열의 숫자. 공백 구분(`.txt` 등) 또는 쉼표 구분(`.csv`). 머리글이 있으면 `--skip-header 1` |
| `--y` | 연속형 반응변수 n개 (한 줄에 하나) |

- 결측값이 있으면 실행을 멈춥니다. 먼저 처리해 주세요.
- 절편은 넣지 않습니다. 프로그램이 y 와 X 의 평균을 빼고 절편 열을 따로 붙입니다.
- 반응변수는 연속형만 지원합니다 (이항 반응용 로지스틱 확장은 이 폴더에 없습니다).

### 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--turns` | 10 | 턴 수. 많을수록 선택 빈도가 안정됩니다 |
| `--partitions` | 변수 약 100개당 1개 | 변수를 나누는 파티션 수 |
| `--seed` | 1 | 난수 시드 |
| `--stage2-rule` | `map` | 2단계 최종 선택 규칙: `map`(사후확률 최대 모형), `mip`(포함확률 > 0.5), `fdr`(FDR 추정) |
| `--freq-threshold` | 0.5 | 이 빈도 이상으로 선택된 변수를 최종 선택으로 기록 |
| `--no-standardize` | 꺼짐 | X 의 열을 표준편차로 나누지 않음 (평균 제거만) |
| `--skip-header` | 0 | 입력 파일에서 건너뛸 줄 수 |

### 출력 (`--out` 폴더)

| 파일 | 내용 |
|---|---|
| `final_selection.txt` | 최종 선택 변수. **X 의 열 번호이며 0부터 셉니다** |
| `selection_frequency.tsv` | 한 번이라도 선택된 변수의 선택 횟수·빈도 (0부터/1부터 센 번호 모두 기록) |
| `run_config.json` | 설정, 시드, 입력 파일 해시, 패키지 버전, 소요 시간 |
| `run_log.txt` | 턴별·파티션별 진행 로그 |
| `intermediate/` | 중간 산출물 (`ee_part*`, `FDR_part*`, `entropy_part*`, `turn_*_final_selection.tsv`) |

## 재현성

같은 입력·같은 설정·같은 시드로 같은 PC 에서 두 번 실행하면 결과 파일이 바이트 단위로 같습니다
(예제 데이터로 확인). 다른 PC 나 다른 numpy/scipy 버전에서는 부동소수점 연산 차이로 결과가 달라질 수 있으므로,
비교할 때는 `run_config.json` 의 버전을 함께 확인하세요.

## 소요 시간

n = 100, p = 300 (파티션 3개), 3턴에 약 106초였습니다 (한 대의 PC 에서 한 번 잰 값).
턴 수와 파티션 수에 대체로 비례합니다. 코어는 하나만 씁니다. 여러 실험을 동시에 돌리려면 실행을 여러 개 띄우면 됩니다.

## 알고리즘 개요

1. 변수를 파티션으로 나눕니다 (열 순서대로 연속 구간).
2. **1단계**: 턴마다 방문할 파티션을 정하고(첫 턴은 전부, 이후는 1개·2개·전부 중 무작위),
   각 파티션에서 SAM · CBS · SSVS 중 하나를 무작위로 골라 실행합니다.
   결과가 현재 후보보다 나으면(사후확률 → 포함확률 → FDR → 홀드아웃 오차 순으로 비교) 교체합니다.
3. **병합**: 파티션별 선택을 모아 후보 목록을 만듭니다.
4. **2단계**: 후보만으로 SAMC 를 다시 실행하고 `--stage2-rule` 에 따라 고릅니다.
5. **집계**: 턴별 최종 선택의 빈도를 세어 `--freq-threshold` 이상인 변수를 최종 선택으로 적습니다.

### 파일 구성

| 파일 | 역할 | 원본 |
|---|---|---|
| `run.py` | 명령줄 실행 스크립트 | |
| `hybrid.py` | 턴 반복 드라이버 (1단계·병합·2단계·집계) | |
| `samcfunction.py`, `metmove2.py`, `metropini2.py` | SAMC 본체와 이동 규칙 | Song & Liang 배포 C 코드 이식 |
| `cost.py` | 음의 로그 사후확률 (논문 식 (7)) | 〃 |
| `Fdr.py`, `lib.py` | 포함확률의 혼합모형 적합과 FDR 추정, 수치 루틴 | 〃 |
| `HybridCBS.py` | CBS / SSVS 제안분포와 Metropolis–Hastings | Kwon et al. 방법 구현 |

## 논문과 다른 점 (알고 쓰세요)

원논문의 방법을 그대로 구현한 것이 아니라 결합·변형한 것입니다.

| 항목 | 논문 | 이 코드 |
|---|---|---|
| 1단계 FDR 기준 α₁ | 15% 또는 10% | 50% (SAM 커널의 보조 선택에만 쓰임) |
| 2단계 선택 | FDR 1% 또는 MAP 모형 | 기본 MAP 모형 |
| ridge τ | 0.01 | 0.05 |
| SAMC gain k₀ | 10·P | 30 (1단계 축약 실행은 15) |
| SAMC 반복 수 | 270·P | 450·P (1단계 축약 실행은 55·P) |
| 1단계의 미선택 변수 재선택 | 2회 반복 | 없음 (턴 반복으로 대체) |
| CBS 사전분포 | 모형 크기 기반 (논문 식 (5)) | 독립 베르누이 |
| CBS 와 SSVS | 한 체인에서 0.9 : 0.1 로 혼합 | 따로 돌려 경쟁 |

에너지 범위는 원본 C 값(1단계 100, 2단계 400)입니다.

## 알려진 한계

- **검증 범위**: 합성 데이터(n = 100, p = 300 및 p = 1,000) 몇 개에서만 동작을 확인했습니다.
  다른 n·p·신호 강도에서의 성능은 확인하지 않았습니다.
- **참 신호 일부 누락**: 확인 실행에서 거짓 변수는 선택되지 않았지만, 참 신호 10개 중 8개, 5개 중 4개만 선택됐습니다.
- **`fdr` 규칙**: 2단계 후보가 10여 개뿐이면 FDR 추정이 불안정해 참 변수를 대부분 버립니다. 기본값이 `map` 인 이유입니다.
- **파티션은 열 순서대로 나눕니다.** 열 순서에 의미가 없다면 미리 섞어도 됩니다.
- **원본 C 와의 출력 대조는 하지 않았습니다.** 코드를 읽어 대조하고 합성 데이터로 동작을 확인한 수준입니다.

## 참고문헌

- Q. Song, F. Liang (2015). A split-and-merge Bayesian variable selection approach for ultrahigh dimensional regression. *JRSS-B* 77(5), 947–972.
- D. Kwon, M. T. Landi, M. Vannucci, H. J. Issaq, D. Prieto, R. M. Pfeiffer (2011). An efficient stochastic search for Bayesian variable selection with high-dimensional correlated predictors. *CSDA* 55, 2807–2818.
