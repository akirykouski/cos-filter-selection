"""Path A evaluation harness on a results-scale dataset.

Extends ml_pipeline.py with:
  - Leave-one-family-out (LOFO) cross-validation, the pre-registered
    headline protocol.
  - 1-NN ablation as a grid-memorization falsifier.
  - Group-stratified split on (model, params, contract) tuple so the
    entire epsilon-ladder for one instance is held out together.
  - A simple damped Carr-Madan FFT pricer as an arms-length comparator
    (Eberlein-Glau-Papapantoleon-style; not in the Junike line).
  - Per-instance and per-method within-tolerance rate plus N* ratio.

Usage:
  python pathA_evaluate.py --csv dataset_pathA_v1.csv --tol 1e-6 \
      --out-prefix ml_pathA_tol6
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cos_filters import (
    CGMYParams, NIGParams, VGParams,
    cgmy_chf, cgmy_cumulants,
    nig_chf, nig_cumulants,
    vg_chf, vg_cumulants,
    cos_put_price,
)


FEATURE_COLS = ["T", "K", "moneyness", "r", "decay_exponent", "decay_exponent2"]
FAMILY_INVARIANT_COLS = ["T", "moneyness", "r", "decay_exponent", "decay_exponent2"]
MODEL_DUMMY_COLS = ["model_VG", "model_CGMY", "model_NIG"]
PARAM_COLS = ["vg_sigma", "vg_nu", "vg_theta",
              "cgmy_C", "cgmy_G", "cgmy_M", "cgmy_Y",
              "nig_alpha", "nig_beta", "nig_delta"]


def prepare(df: pd.DataFrame, label_filter: str, label_N: str, family_invariant: bool = False):
    df = df.copy()
    for m in ("VG", "CGMY", "NIG"):
        df[f"model_{m}"] = (df["model"] == m).astype(int)
    for col in PARAM_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0.0)
    if family_invariant:
        # Strip family-identity one-hot and family-specific parameter block.
        # Keeps only CF-decay slope, moneyness, maturity, r — the cross-family-defensible set.
        feats = FAMILY_INVARIANT_COLS.copy()
    else:
        feats = FEATURE_COLS + MODEL_DUMMY_COLS + [c for c in PARAM_COLS if c in df.columns]
    df = df[df[label_N] > 0].reset_index(drop=True)
    return df, feats


def make_chf_cum(row):
    m = row["model"]
    T_, r_ = float(row["T"]), float(row["r"])
    if m == "VG":
        p = VGParams(sigma=float(row["vg_sigma"]), nu=float(row["vg_nu"]),
                     theta=float(row["vg_theta"]))
        return (lambda u: vg_chf(u, T_, p, r_, 0.0)), vg_cumulants(T_, p, r_, 0.0)
    if m == "CGMY":
        p = CGMYParams(C=float(row["cgmy_C"]), G=float(row["cgmy_G"]),
                       M=float(row["cgmy_M"]), Y=float(row["cgmy_Y"]))
        return (lambda u: cgmy_chf(u, T_, p, r_, 0.0)), cgmy_cumulants(T_, p, r_, 0.0)
    if m == "NIG":
        p = NIGParams(alpha=float(row["nig_alpha"]), beta=float(row["nig_beta"]),
                      delta=float(row["nig_delta"]))
        return (lambda u: nig_chf(u, T_, p, r_, 0.0)), nig_cumulants(T_, p, r_, 0.0)
    raise ValueError(m)


def damped_fft_put_price(chf, S0, K, T, r, alpha=1.5, N=4096, eta=0.25):
    """Eberlein-Glau-Papapantoleon-style damped Carr-Madan FFT put price.

    Carr & Madan (1999) formula adapted for a chf of x_T = log(S_T/S_0):
      C/S_0 = (exp(-alpha*k')/pi) * Re ∫ exp(-i u k') psi(u) du
    where k' = log(K/S_0) and
      psi(u) = exp(-rT) * chf(u - i(alpha+1)) / (alpha^2 + alpha - u^2 + i*(2 alpha + 1) u)

    Then P = C - S_0 + K * exp(-rT) by put-call parity (no dividend).
    Uses Simpson's 1/3 rule on the Fourier integral via FFT.
    """
    lam = 2.0 * math.pi / (N * eta)
    b = N * lam / 2.0
    k_prime = math.log(K / S0)
    u = np.arange(N) * eta
    chf_arg = u - 1j * (alpha + 1.0)
    denom = (alpha**2 + alpha - u**2) + 1j * (2.0 * alpha + 1.0) * u
    psi = math.exp(-r * T) * chf(chf_arg) / denom
    # Simpson's 1/3 weights: 1, 4, 2, 4, 2, ..., 4, 1 (N must be odd-length+1; use even N)
    simpson = np.ones(N)
    simpson[1:-1:2] = 4.0
    simpson[2:-1:2] = 2.0
    simpson /= 3.0
    integrand = np.exp(1j * b * u) * psi * simpson * eta
    fft_vals = np.fft.fft(integrand).real
    k_grid = -b + lam * np.arange(N)
    idx = int(round((k_prime + b) / lam))
    if idx < 0 or idx >= N:
        return float("nan")
    call_over_S0 = math.exp(-alpha * k_grid[idx]) / math.pi * fft_vals[idx]
    call = S0 * call_over_S0
    # Put-call parity
    put = call - S0 + K * math.exp(-r * T)
    return put


def _bs_put_price(S0, K, T, r, sigma):
    """Black-Scholes put price, used for sanity tests."""
    from math import erf, sqrt, log, exp
    if T <= 0 or sigma <= 0:
        return max(K - S0, 0.0)
    d1 = (log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    Nd1 = 0.5 * (1.0 + erf(d1 / sqrt(2)))
    Nd2 = 0.5 * (1.0 + erf(d2 / sqrt(2)))
    return K * exp(-r * T) * (1.0 - Nd2) - S0 * (1.0 - Nd1)


def egp_self_test():
    """Sanity test: BS limit. chf(u) = exp(i u (r - sigma^2/2) T - 0.5 sigma^2 T u^2).

    Returns the (BS_price, FFT_price, abs_error) tuple for a vanilla case.
    """
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20
    bs = _bs_put_price(S0, K, T, r, sigma)
    chf_bs = lambda u: np.exp(1j * u * (r - 0.5 * sigma ** 2) * T - 0.5 * sigma ** 2 * T * u ** 2)
    fft_price = damped_fft_put_price(chf_bs, S0, K, T, r, alpha=1.5, N=4096, eta=0.25)
    err = abs(bs - fft_price)
    return bs, fft_price, err


def eval_method(name, yf_pred, yN_pred, yf_true, yN_true,
                test_rows, ref_prices, tol):
    filter_acc = float((yf_pred == yf_true).mean())
    n_mae = float(np.mean(np.abs(yN_pred - yN_true)))
    within = 0
    err_list = []
    n_star_ratio = []
    for i in range(len(yf_pred)):
        row = test_rows.iloc[i]
        chf, cum = make_chf_cum(row)
        try:
            price = cos_put_price(
                chf=chf, cumulants=cum,
                S0=float(row["S0"]), K=float(row["K"]),
                T=float(row["T"]), r=float(row["r"]),
                N=int(max(8, yN_pred[i])), L=10.0,
                filter_name=str(yf_pred[i]),
            )
            err = abs(price - ref_prices[i])
        except Exception:
            err = float("inf")
        err_list.append(err)
        if err < tol:
            within += 1
        if yN_true[i] > 0:
            n_star_ratio.append(yN_pred[i] / yN_true[i])
    return {
        "method": name,
        "filter_acc": filter_acc,
        "N_MAE": n_mae,
        "within_tol_frac": within / max(1, len(yf_pred)),
        "mean_N_pred": float(np.mean(yN_pred)),
        "mean_N_oracle": float(np.mean(yN_true)),
        "n_star_ratio_mean": float(np.mean(n_star_ratio)) if n_star_ratio else float("nan"),
        "median_err": float(np.median(err_list)),
    }


def eval_egp(test_rows, ref_prices, tol, alpha=1.5, N=4096, eta=0.25):
    """EGP damped Carr-Madan FFT — fixed alpha/N. No filter, no learning."""
    within = 0
    err_list = []
    for i in range(len(test_rows)):
        row = test_rows.iloc[i]
        chf, _ = make_chf_cum(row)
        try:
            price = damped_fft_put_price(
                chf, float(row["S0"]), float(row["K"]),
                float(row["T"]), float(row["r"]),
                alpha=alpha, N=N, eta=eta,
            )
            err = abs(price - ref_prices[i])
        except Exception:
            err = float("inf")
        err_list.append(err)
        if err < tol:
            within += 1
    return {
        "method": f"EGP damped FFT (alpha={alpha}, N={N}, eta={eta})",
        "filter_acc": float("nan"),
        "N_MAE": float("nan"),
        "within_tol_frac": within / max(1, len(test_rows)),
        "mean_N_pred": float(N),
        "mean_N_oracle": float("nan"),
        "n_star_ratio_mean": float("nan"),
        "median_err": float(np.median(err_list)),
    }


def fit_per_filter_N(Xtr, yf_tr, yN_tr, seed):
    """Train one log-N regressor per filter class; return a dict {filter -> regressor}.

    Each class regressor is trained only on the training rows where that filter was
    optimal, so the regressor learns the conditional log-N distribution for that
    filter alone — addressing the unified-N-regressor under-shoot identified in
    Path-A diagnosis.
    """
    out = {}
    for cls in np.unique(yf_tr):
        mask = yf_tr == cls
        if mask.sum() < 10:
            # Too few examples; fall back to a global regressor on all rows.
            reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
            reg.fit(Xtr, np.log(yN_tr.astype(float)))
            out[cls] = reg
            continue
        reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
        reg.fit(Xtr[mask], np.log(yN_tr[mask].astype(float)))
        out[cls] = reg
    return out


def predict_per_filter_N(per_filter_reg, Xte, yfp, global_reg_fallback):
    """For each test row, apply the regressor matching the predicted filter."""
    yNp = np.zeros(len(yfp), dtype=float)
    for i, cls in enumerate(yfp):
        reg = per_filter_reg.get(cls, global_reg_fallback)
        yNp[i] = np.exp(reg.predict(Xte[i:i+1])[0])
    return np.clip(yNp.round().astype(int), 8, 4096)


def run_split(name, df_tr, df_te, feats, label_filter, label_N, tol, seed,
              per_filter_N: bool = False, include_egp: bool = True):
    """Train all baselines on df_tr, evaluate on df_te."""
    Xtr = df_tr[feats].to_numpy()
    Xte = df_te[feats].to_numpy()
    yf_tr = df_tr[label_filter].to_numpy()
    yf_te = df_te[label_filter].to_numpy()
    yN_tr = df_tr[label_N].to_numpy()
    yN_te = df_te[label_N].to_numpy()
    ref_prices = df_te["ref_price"].to_numpy()

    # Merge rare classes to "none"
    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)

    sc = StandardScaler().fit(Xtr)
    Xtr_s = sc.transform(Xtr)
    Xte_s = sc.transform(Xte)

    results = []

    # Baseline (a): no filter + median N
    median_N_none = int(np.median(yN_tr[yf_tr == "none"])) if (yf_tr == "none").any() else int(np.median(yN_tr))
    yfp = np.array(["none"] * len(yf_te))
    yNp = np.full(len(yN_te), median_N_none, dtype=int)
    results.append(eval_method("no-filter + median N", yfp, yNp, yf_te, yN_te, df_te, ref_prices, tol))

    # Baseline (b): single best fixed filter — most-frequent training label
    best_fixed = pd.Series(yf_tr).value_counts().idxmax()
    yfp = np.array([best_fixed] * len(yf_te))
    yNp = np.full(len(yN_te), int(np.median(yN_tr)), dtype=int)
    results.append(eval_method(f"single-best-fixed ({best_fixed})", yfp, yNp, yf_te, yN_te, df_te, ref_prices, tol))

    # Oracle (filter from labels)
    yfp = yf_te.copy()
    yNp = yN_te.copy()
    results.append(eval_method("oracle (filter + N)", yfp, yNp, yf_te, yN_te, df_te, ref_prices, tol))

    # 1-NN ablation (grid-memorization probe)
    knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
    knn.fit(Xtr, yf_tr)
    yfp = knn.predict(Xte)
    yNp = np.full(len(yN_te), int(np.median(yN_tr)), dtype=int)
    results.append(eval_method("1-NN ablation", yfp, yNp, yf_te, yN_te, df_te, ref_prices, tol))

    # Train classifiers (DT, RF, MLP)
    classifiers = {
        "DT": (DecisionTreeClassifier(max_depth=12, random_state=seed), Xtr, Xte),
        "RF": (RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed), Xtr, Xte),
        "MLP": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=seed), Xtr_s, Xte_s),
    }

    # Global log-N regressor (used as fallback for per-filter mode and as default for unified mode)
    global_reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
    global_reg.fit(Xtr, np.log(yN_tr.astype(float)))

    if per_filter_N:
        per_filter_reg = fit_per_filter_N(Xtr, yf_tr, yN_tr, seed)
    else:
        per_filter_reg = None

    for label, (clf, Xtr_, Xte_) in classifiers.items():
        clf.fit(Xtr_, yf_tr)
        yfp = clf.predict(Xte_)
        if per_filter_N:
            yNp = predict_per_filter_N(per_filter_reg, Xte, yfp, global_reg)
        else:
            yNp = np.clip(np.exp(global_reg.predict(Xte)).round().astype(int), 8, 4096)
        method_name = f"{label} 1-step" + (" (per-filter N)" if per_filter_N else "")
        results.append(eval_method(method_name, yfp, yNp, yf_te, yN_te, df_te, ref_prices, tol))

    # EGP damped FFT (arms-length non-Junike-line comparator); skip if requested
    if include_egp:
        results.append(eval_egp(df_te, ref_prices, tol))

    out = pd.DataFrame(results)
    out["split"] = name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset_pathA_v1.csv")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--label-suffix", default="tol6")
    ap.add_argument("--seed", type=int, default=20260513)
    ap.add_argument("--out-prefix", default="ml_pathA_tol6")
    ap.add_argument("--family-invariant", action="store_true",
                    help="Use family-invariant feature set (no family one-hot, no family-specific params)")
    ap.add_argument("--per-filter-N", action="store_true",
                    help="Use a separate log-N regressor per filter class")
    ap.add_argument("--skip-egp", action="store_true",
                    help="Skip the EGP damped FFT comparator (run RF/baselines only)")
    args = ap.parse_args()

    df_raw = pd.read_csv(args.csv)
    label_filter = f"best_filter_{args.label_suffix}" if args.label_suffix else "best_filter"
    label_N = f"best_N_{args.label_suffix}" if args.label_suffix else "best_N"
    df, feats = prepare(df_raw, label_filter, label_N, family_invariant=args.family_invariant)
    config_tag = []
    if args.family_invariant:
        config_tag.append("FAMILY-INVARIANT features")
    else:
        config_tag.append("ALL features (family + params)")
    config_tag.append("per-filter N" if args.per_filter_N else "unified N")
    config_tag.append("no-EGP" if args.skip_egp else "with-EGP")
    print(f"Config: {' | '.join(config_tag)}")
    print(f"Features ({len(feats)}): {feats}")
    print(f"Loaded {len(df)} labeled rows from {args.csv} (label={label_filter})")
    print(f"Per-family counts:\n{df['model'].value_counts().to_string()}")
    print(f"Best-filter distribution:\n{df[label_filter].value_counts().to_string()}\n")

    t0 = time.time()
    all_results = []

    # Group-stratified random split by row index (each row is one (model, params, contract) tuple)
    rng = np.random.default_rng(args.seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    cut = int(0.75 * len(df))
    train_idx, test_idx = idx[:cut], idx[cut:]
    out_rand = run_split("random_75_25", df.iloc[train_idx], df.iloc[test_idx],
                         feats, label_filter, label_N, args.tol, args.seed,
                         per_filter_N=args.per_filter_N, include_egp=not args.skip_egp)
    print("=== Random 75/25 split ===")
    print(out_rand[["method", "filter_acc", "within_tol_frac", "n_star_ratio_mean"]].to_string(index=False))
    print()
    all_results.append(out_rand)

    # Leave-one-family-out
    for held_out in ("VG", "CGMY", "NIG"):
        df_tr = df[df["model"] != held_out].reset_index(drop=True)
        df_te = df[df["model"] == held_out].reset_index(drop=True)
        out_lofo = run_split(f"LOFO_{held_out}", df_tr, df_te,
                             feats, label_filter, label_N, args.tol, args.seed,
                             per_filter_N=args.per_filter_N, include_egp=not args.skip_egp)
        print(f"=== LOFO holdout: {held_out} (n_train={len(df_tr)}, n_test={len(df_te)}) ===")
        print(out_lofo[["method", "filter_acc", "within_tol_frac", "n_star_ratio_mean"]].to_string(index=False))
        print()
        all_results.append(out_lofo)

    res = pd.concat(all_results, ignore_index=True)
    res.to_csv(f"{args.out_prefix}_results.csv", index=False)
    print(f"Wrote {args.out_prefix}_results.csv ({len(res)} rows)")

    # Headline summary
    print("=" * 70)
    print(f"Headline (within-tol rate at tol={args.tol:.0e}, config: {' | '.join(config_tag)}):")
    print("=" * 70)
    hl = res.pivot_table(index="method", columns="split", values="within_tol_frac")
    print(hl.to_string())
    hl.to_csv(f"{args.out_prefix}_headline.csv")

    # H1 check (or H1' if running family-invariant): LOFO within-tol rate average for RF
    rf_method = "RF 1-step (per-filter N)" if args.per_filter_N else "RF 1-step"
    rf_lofo = res[(res["method"] == rf_method) & res["split"].str.startswith("LOFO_")]
    if len(rf_lofo):
        h = float(rf_lofo["within_tol_frac"].mean())
        h_label = "H1'" if args.family_invariant else "H1"
        thr = 0.70 if args.family_invariant else 0.75
        print(f"\n{h_label} check: mean {rf_method} LOFO within-tol rate at tol={args.tol:.0e} = {h*100:.1f}%")
        print(f"  Threshold (pre-registered) = {thr*100:.1f}%; result = {'PASS' if h >= thr else 'FAIL'}")

    dt = time.time() - t0
    print(f"\nTotal evaluation time: {dt:.1f}s")


if __name__ == "__main__":
    main()
