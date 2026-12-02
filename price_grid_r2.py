"""Price grid with twelve filters for the second supervisor review.

Same method as `price_grid.py`: for one option the characteristic function and
the put payoff coefficients are evaluated once up to k = 4096, and the COS
price for every (filter, N) pair is a weighted partial sum of that vector.
The filters are the nine of the catalogue plus exponential filters of order
p = 8, 12 and 16 (Gottlieb-Shu form exp(-alpha |k/N|^p) with
alpha = -log(machine epsilon), as `cos_filters.filter_exponential`).

The N grid is the 13-point labelling grid of build_dataset.py extended by
2048, 3072 and 4096 (16 points).

Checks, printed and asserted:
  * for the nine catalogue filters, the first grid N meeting the tolerance
    reproduces the `<filter>_N` label columns of the dataset;
  * a random sample of (row, filter, N) prices is recomputed one by one with
    `cos_filters.cos_put_price` (for p = 8, 12, 16 through a temporary
    registry entry with the same formula) and must agree to 1e-10;
  * with --compare, the nine catalogue filters must equal an existing
    `price_grid.py` output.

Run: .venv/bin/python -u price_grid_r2.py --csv X.csv --out Y.npz [--compare price_grid_v5.npz]
"""
from __future__ import annotations

import argparse
import math
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import cos_filters
from build_dataset import FILTERS, N_GRID
from cos_filters import _put_cosine_coeffs, apply_filter, cos_put_price, filter_exponential
from pathA_evaluate import make_chf_cum

HIGH_ORDER = {"exp_p8": 8, "exp_p12": 12, "exp_p16": 16}
FILTERS12 = list(FILTERS) + list(HIGH_ORDER)
N_EXT = list(N_GRID) + [2048, 3072, 4096]
N_MAX = max(N_EXT)
L = 10.0
TOL = 1e-6


def weights(f: str, N: int) -> np.ndarray:
    k = np.arange(N + 1)
    if f == "none":
        return np.ones(N + 1)
    if f in HIGH_ORDER:
        return filter_exponential(k / N, HIGH_ORDER[f])
    return apply_filter(f, k, N)


_W = {f: [weights(f, N) for N in N_EXT] for f in FILTERS12}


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
    out = np.empty((len(FILTERS12), len(N_EXT)))
    for i, f in enumerate(FILTERS12):
        for j, N in enumerate(N_EXT):
            out[i, j] = disc * float(np.dot(base[: N + 1], _W[f][j]))
    return out


def _chunk(df_part: pd.DataFrame) -> np.ndarray:
    return np.stack([row_prices(r) for _, r in df_part.iterrows()])


def first_success(err: np.ndarray, grid) -> np.ndarray:
    ok = np.isfinite(err) & (err < TOL)
    idx = np.where(ok.any(-1), ok.argmax(-1), -1)
    return np.where(idx >= 0, np.asarray(grid)[np.maximum(idx, 0)], -1)


def direct_price(row, f: str, N: int) -> float:
    """One price through cos_filters.cos_put_price (the original pricer)."""
    chf, cum = make_chf_cum(row)
    added = False
    if f in HIGH_ORDER and f not in cos_filters.FILTER_REGISTRY:
        p = HIGH_ORDER[f]
        cos_filters.FILTER_REGISTRY[f] = (f, lambda eta, p=p: filter_exponential(eta, p), p)
        added = True
    try:
        return cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]), K=float(row["K"]),
                             T=float(row["T"]), r=float(row["r"]), N=int(N), L=L, filter_name=f)
    finally:
        if added:
            del cos_filters.FILTER_REGISTRY[f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None, help="price_grid.py output to compare the nine filters with")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-check", type=int, default=600)
    args = ap.parse_args()
    t0 = time.time()
    df = pd.read_csv(args.csv)
    if "best_N_tol6" in df.columns:
        df = df[df["best_N_tol6"] > 0].reset_index(drop=True)
    bounds = np.linspace(0, len(df), args.workers * 8 + 1).astype(int)
    parts = [df.iloc[s:e] for s, e in zip(bounds[:-1], bounds[1:]) if e > s]
    with Pool(args.workers) as pool:
        prices = np.concatenate(pool.map(_chunk, parts))
    print(f"Priced {len(df)} rows x {len(FILTERS12)} filters x {len(N_EXT)} N "
          f"in {time.time() - t0:.0f}s", flush=True)

    ref = df["ref_price"].to_numpy()
    err = np.abs(prices - ref[:, None, None])
    fs = first_success(err[:, :, : len(N_GRID)], N_GRID)
    worst = 1.0
    for i, f in enumerate(FILTERS):
        agree = float((fs[:, i] == df[f"{f}_N"].to_numpy()).mean())
        worst = min(worst, agree)
        print(f"  {f:12s} first-success N reproduces label column: {agree * 100:.3f}%")
    assert worst == 1.0, "price grid does not reproduce the label columns"

    rng = np.random.default_rng(20261025)
    rows = rng.integers(0, len(df), args.n_check)
    fis = rng.integers(0, len(FILTERS12), args.n_check)
    njs = rng.integers(0, len(N_EXT), args.n_check)
    diffs = []
    for r_, fi, nj in zip(rows, fis, njs):
        d = direct_price(df.iloc[int(r_)], FILTERS12[fi], N_EXT[nj])
        g = prices[r_, fi, nj]
        if np.isfinite(d) or np.isfinite(g):
            diffs.append(abs(d - g))
    max_diff = float(np.max(diffs))
    print(f"Direct cos_put_price check on {len(diffs)} random (row, filter, N): max |diff| = {max_diff:.3e}")
    assert max_diff < 1e-10, "price grid disagrees with cos_put_price"

    if args.compare:
        z = np.load(args.compare, allow_pickle=True)
        old = z["prices"]
        assert [str(f) for f in z["filters"]] == list(FILTERS)
        assert old.shape == prices[:, : len(FILTERS)].shape
        both = np.isfinite(old) & np.isfinite(prices[:, : len(FILTERS)])
        same_nan = (np.isfinite(old) == np.isfinite(prices[:, : len(FILTERS)])).all()
        dmax = float(np.abs(old[both] - prices[:, : len(FILTERS)][both]).max())
        print(f"Compare with {args.compare}: same finiteness {same_nan}, max |diff| = {dmax:.3e}")
        assert same_nan and dmax == 0.0, "nine-filter block differs from the existing grid"

    np.savez_compressed(args.out, prices=prices, filters=np.array(FILTERS12),
                        n_grid=np.array(N_EXT), n_label_grid=np.array(N_GRID),
                        ref_price=ref, model=df["model"].to_numpy().astype(str))
    print(f"Wrote {args.out}. Total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
