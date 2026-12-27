"""동작 확인용 예제 데이터 생성 (참 신호의 위치를 아는 합성 데이터).

    python make_example_data.py --out example_data --n 100 --p 300 --seed 0

X 는 서로 상관(rho)이 있는 정규분포, 참 신호는 --signals 개를 고르게 배치한다.
생성물: X.txt, y.txt, true_signals.txt (열 번호, 0부터 셈)
"""
import argparse
import os

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="example_data")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--p", type=int, default=300)
    ap.add_argument("--signals", type=int, default=5)
    ap.add_argument("--rho", type=float, default=0.25, help="변수 간 공통 상관")
    ap.add_argument("--beta", type=float, default=1.0, help="신호 크기 (부호는 번갈아)")
    ap.add_argument("--sigma", type=float, default=1.0, help="오차 표준편차")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    common = rng.standard_normal((a.n, 1))
    X = np.sqrt(a.rho) * common + np.sqrt(1.0 - a.rho) * rng.standard_normal((a.n, a.p))
    true_idx = (np.arange(a.signals) * (a.p // a.signals) + (a.p // a.signals) // 2).astype(int)
    beta = a.beta * np.where(np.arange(a.signals) % 2 == 0, 1.0, -1.0)
    y = X[:, true_idx] @ beta + a.sigma * rng.standard_normal(a.n)

    os.makedirs(a.out, exist_ok=True)
    np.savetxt(os.path.join(a.out, "X.txt"), X, fmt="%.6f")
    np.savetxt(os.path.join(a.out, "y.txt"), y, fmt="%.6f")
    np.savetxt(os.path.join(a.out, "true_signals.txt"), true_idx[None, :], fmt="%d")
    print(f"{a.out}/ 에 X.txt ({a.n} x {a.p}), y.txt, true_signals.txt 저장")
    print("참 신호 열 번호(0부터):", true_idx.tolist())


if __name__ == "__main__":
    main()
