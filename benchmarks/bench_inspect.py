"""Measure how long `datasentry.inspect` takes on synthetic tables of increasing size.

    python benchmarks/bench_inspect.py              # default sizes
    python benchmarks/bench_inspect.py --rows 1000000 --cols 30

Results depend heavily on hardware, column types and how many issues are found.
Run it on your own machine before quoting numbers.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import pandas as pd

import datasentry


def make_frame(rows: int, cols: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {}
    for i in range(cols):
        kind = i % 4
        if kind == 0:
            data[f"num_{i}"] = rng.normal(size=rows)
        elif kind == 1:
            data[f"int_{i}"] = rng.integers(0, 1000, rows)
        elif kind == 2:
            data[f"cat_{i}"] = rng.choice(["a", "b", "c", "d", "e"], rows)
        else:
            data[f"skew_{i}"] = rng.lognormal(3, 1, rows)
    df = pd.DataFrame(data)
    df["label"] = rng.choice([0, 1], rows, p=[0.8, 0.2])
    df.iloc[: rows // 20, 0] = np.nan
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="*", default=[10_000, 100_000, 1_000_000])
    parser.add_argument("--cols", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()

    print(f"Python {platform.python_version()} · pandas {pd.__version__} · {platform.machine()} · {platform.system()}")
    print(f"{'rows':>10} {'cols':>5} {'best (s)':>9} {'issues':>7}")
    for rows in args.rows:
        df = make_frame(rows, args.cols)
        times = []
        report = None
        for _ in range(args.repeat):
            start = time.perf_counter()
            report = datasentry.inspect(df)
            times.append(time.perf_counter() - start)
        print(f"{rows:>10,} {args.cols + 1:>5} {min(times):>9.2f} {len(report.issues):>7}")


if __name__ == "__main__":
    main()
