"""SAMC + CBS 하이브리드 변수선택 실행 스크립트.

예)
    python run.py --x data/X.txt --y data/y.txt --out results/exp1 --turns 100 --seed 1

입력
    X : 표본 n행 x 변수 p열의 숫자 파일 (공백 구분 .txt 또는 쉼표 구분 .csv, 머리글 없음)
    y : n개의 숫자 (한 줄에 하나)
출력 (--out 폴더)
    final_selection.txt       최종 선택 변수 (X의 열 번호, 0부터 셈)
    selection_frequency.tsv   변수별 턴 간 선택 횟수·빈도
    run_config.json           이 실행의 설정·시드·입력 해시·패키지 버전
    run_log.txt               실행 로그
    intermediate/             턴별·파티션별 중간 산출물
"""
import os

# 수치 라이브러리(BLAS)의 스레드 수를 1로 고정한다. 반드시 numpy 를 불러오기 전에 해야 한다.
# 이 알고리즘은 작은 행렬 연산을 수십만 번 반복하므로, 스레드를 여러 개 쓰면 오히려
# 크게 느려진다 (코어를 전부 점유하면서 수십 배 느려지는 것을 확인함).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import hashlib
import json
import platform
import sys
import time


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description="SAMC + CBS 하이브리드 변수선택")
    ap.add_argument("--x", required=True, help="설명변수 행렬 파일 (n행 x p열)")
    ap.add_argument("--y", required=True, help="반응변수 파일 (n개)")
    ap.add_argument("--out", required=True, help="결과 폴더")
    ap.add_argument("--turns", type=int, default=10, help="턴 수 (기본 10)")
    ap.add_argument("--partitions", type=int, default=None,
                    help="파티션 수 (기본: 파티션당 변수 약 100개)")
    ap.add_argument("--seed", type=int, default=1, help="난수 시드 (기본 1)")
    ap.add_argument("--stage2-rule", choices=["map", "mip", "fdr"], default="map",
                    help="2단계 최종 선택 규칙 (기본 map)")
    ap.add_argument("--freq-threshold", type=float, default=0.5,
                    help="최종 선택으로 적을 턴 간 선택 빈도 기준 (기본 0.5)")
    ap.add_argument("--no-standardize", action="store_true",
                    help="X의 열을 표준편차로 나누지 않는다 (평균 제거만)")
    ap.add_argument("--skip-header", type=int, default=0, help="입력 파일에서 건너뛸 머리글 줄 수")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)

    import numpy
    import scipy
    config = {
        "x": os.path.abspath(args.x), "y": os.path.abspath(args.y),
        "x_md5": _md5(args.x), "y_md5": _md5(args.y),
        "turns": args.turns, "partitions": args.partitions, "seed": args.seed,
        "stage2_rule": args.stage2_rule, "freq_threshold": args.freq_threshold,
        "standardize": not args.no_standardize, "skip_header": args.skip_header,
        "python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    import hybrid

    log = open(os.path.join(args.out, "run_log.txt"), "w", encoding="utf-8")
    old_stdout = sys.stdout
    sys.stdout = _Tee(old_stdout, log)
    t0 = time.time()
    try:
        result = hybrid.run_hybrid(
            args.x, args.y, args.out, turns=args.turns, partitions=args.partitions,
            seed=args.seed, stage2_rule=args.stage2_rule,
            standardize=not args.no_standardize, skip_header=args.skip_header,
            freq_threshold=args.freq_threshold)
    finally:
        sys.stdout = old_stdout
        log.close()

    config.update({
        "elapsed_seconds": round(time.time() - t0, 1),
        "n_samples": result["n_samples"], "n_features": result["n_features"],
        "partitions_used": result["partitions"], "n_turns_scored": result["n_turns_scored"],
        "selected": result["selected"],
    })
    with open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"\n결과 폴더: {os.path.abspath(args.out)}")
    print(f"최종 선택 ({len(result['selected'])}개): {result['selected']}")
    print(f"소요 시간: {config['elapsed_seconds']}초")


if __name__ == "__main__":
    main()
