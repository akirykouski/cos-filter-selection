"""Full (filter, N) price grid for every row of the v5 dual-oracle dataset.

For one option the COS series terms do not depend on N except through the
filter weights w(k/N) and the cut-off k <= N. So the characteristic function
and the payoff coefficients are evaluated once up to k = N_MAX, and the price
for every (filter, N) pair is a weighted partial sum of the same vector. The
result is numerically the same quantity that `cos_filters.cos_put_price`
returns (L = 10, same truncation interval).

The grid is the labelling grid N_GRID of build_dataset.py extended by
2048, 3072 and 4096. The extension is used only to check whether a filter
that meets the tolerance at some N keeps meeting it at larger N.

Output: price_grid_v5.npz with
  prices  float64 (n_rows, n_filters, n_N)
  filters, n_grid, ref_price, model
Also checks that the first grid N meeting |price - ref| < 1e-6 reproduces the
`<filter>_N` label columns of the dataset.

Run: .venv/bin/python -u price_grid.py [--csv dataset_pathA_v5_dual_oracle.csv]
"""
from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from build_dataset import FILTERS, N_GRID
from cos_filters import _put_cosine_coeffs, apply_filter
from pathA_evaluate import make_chf_cum

N_EXT = list(N_GRID) + [2048, 3072, 4096]
N_MAX = max(N_EXT)
L = 10.0
TOL = 1e-6

# filter weights for every (filter, N): w[f][j] has length N_EXT[j] + 1
_W = {f: [apply_filter(f, np.arange(N + 1), N) if f != "none" else np.ones(N + 1)
          for N in N_EXT] for f in FILTERS}


def row_prices(row) -> np.ndarray:
    chf, (c1, c2, c4) = make_chf_cum(row)
    S0, K, T, r = float(row["S0"]), float(row["K"]), float(row["T"]), float(row["r"])
    half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
    x0 = math.log(S0 / K)
    a_y, b_y = c1 - half + x0, c1 + half + x0
    width = b_y - a_y
    k = np.arange(N_MAX + 1)
    u = k * np.pi / width
    g = _put_cosine_coeffs(K, a_y, b_y, N_MAX)
    with np.errstate(all="ignore"):
        base = (chf(u) * np.exp(1j * u * (x0 - a_y))).real * g
    base[0] *= 0.5
    disc = math.exp(-r * T)
    out = np.empty((len(FILTERS), len(N_EXT)))
    for i, f in enumerate(FILTERS):
        for j, N in enumerate(N_EXT):
            out[i, j] = disc * float(np.dot(base[: N + 1], _W[f][j]))
    return out


def _chunk(df_part: pd.DataFrame) -> np.ndarray:
    return np.stack([row_prices(r) for _, r in df_part.iterrows()])


def first_success(err: np.ndarray, grid: list[int]) -> np.ndarray:
    """First grid N with err < TOL along the last axis, -1 if none."""
    ok = np.isfinite(err) & (err < TOL)
    idx = np.where(ok.any(-1), ok.argmax(-1), -1)
    return np.where(idx >= 0, np.asarray(grid)[np.maximum(idx, 0)], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset_pathA_v5_dual_oracle.csv")
    ap.add_argument("--out", default="price_grid_v5.npz")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(args.csv)
    bounds = np.linspace(0, len(df), args.workers * 8 + 1).astype(int)
    parts = [df.iloc[s:e] for s, e in zip(bounds[:-1], bounds[1:])]
    with Pool(args.workers) as pool:
        prices = np.concatenate(pool.map(_chunk, parts))
    print(f"Priced {len(df)} rows x {len(FILTERS)} filters x {len(N_EXT)} N "
          f"in {time.time() - t0:.0f}s", flush=True)

    ref = df["ref_price"].to_numpy()
    err = np.abs(prices - ref[:, None, None])
    n_lab = len(N_GRID)
    fs = first_success(err[:, :, :n_lab], N_GRID)
    agree = []
    for i, f in enumerate(FILTERS):
        lab = df[f"{f}_N"].to_numpy()
        agree.append((fs[:, i] == lab).mean())
        print(f"  {f:12s} first-success N reproduces label column: {agree[-1] * 100:.3f}%")
    print(f"Overall label reproduction: {np.mean(agree) * 100:.3f}%")

    np.savez_compressed(args.out, prices=prices, filters=np.array(FILTERS),
                        n_grid=np.array(N_EXT), n_label_grid=np.array(N_GRID),
                        ref_price=ref, model=df["model"].to_numpy().astype(str))
    print(f"Wrote {args.out}. Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
