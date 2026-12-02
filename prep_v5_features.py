"""Add the H1' family-invariant features to a relabelled dataset.

Adds:
  - cf_alg_order: numerically fitted CF decay-exponent slope (identical
    procedure for every family; pathA_E1_smoothness.alg_order).
  - s_analytic: analytic fractional-Sobolev index per pre-registered Table 1
    (VG 1/2, NIG 1/2, CGMY (2-Y)/2).

Usage: .venv/bin/python -u prep_v5_features.py --in X.csv --out Y.csv
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from pathA_E1_smoothness import alg_order, row_chf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    t0 = time.time()

    df = pd.read_csv(args.infile)
    if "cf_alg_order" not in df.columns:
        df["cf_alg_order"] = [alg_order(row_chf(r)) for _, r in df.iterrows()]
    s = np.where(df["model"] == "CGMY", (2.0 - df["cgmy_Y"].fillna(0.0)) / 2.0, 0.5)
    df["s_analytic"] = s
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows with cf_alg_order + s_analytic to {args.out} "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
