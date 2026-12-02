"""H1' confirmatory run on the full-scale dual-oracle dataset (pre-registered protocol).

Executes the follow-on hypothesis H1' exactly as pre-registered in
preregistration.md ("Pre-registered direction of follow-on H1'"):

  - Scale: 30,000 instances per family, scrambled-Sobol QMC sampling
    (dataset_pathA_v4_qmc30k.csv, seed 20260828), dual-oracle label-eligibility
    gate and independent adaptive-Fourier reference (relabelled v5 file).
  - Feature set (family-invariant, fixed in advance): the numerically fitted CF
    decay-exponent slope `cf_alg_order` (identical fitting procedure for every
    family, E1/E4-validated), moneyness K/S0, maturity T, and the analytic
    fractional-Sobolev index `s_analytic` read off the Levy triplet per the
    pre-registered Table 1: VG s=1/2, NIG s=1/2, CGMY s=(2-Y)/2. The
    family-identity one-hot and the family-specific parameter block are excluded.
  - Decision rule: one log-N random-forest regressor per filter class (trained on
    that filter's own first-success column `<filter>_N`, on every row where the
    filter reaches the tolerance; see fit_per_filter); for each test instance and each
    filter the regressor's predictive interval is summarized by the 90th
    percentile of the per-tree predictions, and the deployed decision picks the
    (filter, N) pair with the LOWEST such N -- lowest predicted cost satisfying
    epsilon under the predictive interval. Quantile q=0.90 fixed before any
    result was seen.
  - Protocol: leave-one-family-out, epsilon = 1e-6, within-tolerance scored by
    re-pricing every test instance at the chosen (filter, N) against the
    dual-oracle reference price.
  - Verdict (asymmetric rule binds): LOFO mean >= 72.0% confirms H1' outright;
    mean in [70.0, 72.0) is a tie; mean < 70.0% refutes H1'. Run over the six
    repo-standard seeds {20260513, 7, 101, 2027, 31337, 99}; the confirmatory
    statement uses the six-seed mean and min.
  - Contingency: the repaired EGP comparator (Appendix E L15, resolved
    2026-05-14) must pass its analytic-CF sanity battery (egp_self_test) in this
    same run, and enters the comparator panel (headline seed).

Outputs: ml_pathA_h1prime.csv (per seed/fold), ml_pathA_h1prime_panel.csv
(comparator panel, headline seed). Exit 0 on completion; verdicts printed.

Usage: .venv/bin/python -u pathA_h1prime.py [--csv dataset_pathA_v5_dual_oracle.csv]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier

from pathA_evaluate import (
    eval_method, eval_egp, egp_self_test, make_chf_cum,
)

BASE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6
SEEDS = [20260513, 7, 101, 2027, 31337, 99]
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"
FEATS = ["cf_alg_order", "moneyness", "T", "s_analytic"]
QUANTILE = 0.90


def fit_per_filter(df_tr, seed):
    """One regressor per filter, trained on that filter's OWN minimal-N column.

    The pre-registration reads "a regressor per filter predicts the minimal N
    achieving epsilon" -- that target is the per-filter `<filter>_N` column
    (the smallest N at which THAT filter meets the tolerance on THAT row),
    available for every row where it is reachable, NOT the winning best_N on
    the subset of rows where the filter happened to be optimal. (A first
    implementation used the latter; trained that way each regressor
    extrapolates far below the N its filter actually needs on non-winning
    rows and the argmin decision collapses. Corrected 2026-08-29 to the
    registered target definition before any verdict was recorded.)
    """
    Xtr = df_tr[FEATS].to_numpy()
    regs = {}
    for col in df_tr.columns:
        if not col.endswith("_N") or col.startswith(("best", "oracle_")):
            continue
        yN = df_tr[col].to_numpy().astype(float)
        mask = yN > 0
        if mask.sum() < 100:
            continue
        reg = RandomForestRegressor(n_estimators=200, n_jobs=4, random_state=seed)
        reg.fit(Xtr[mask], np.log(yN[mask]))
        regs[col[:-2]] = reg
    return regs


def predict_h1prime(regs, Xte):
    """Per filter: 90th-percentile per-tree predicted N. Decision: min-N filter."""
    n = len(Xte)
    qN = {}
    for cls, reg in regs.items():
        tree_preds = np.stack([t.predict(Xte).astype(np.float32) for t in reg.estimators_])
        qN[cls] = np.exp(np.quantile(tree_preds, QUANTILE, axis=0))
    filters = list(qN)
    mat = np.stack([qN[c] for c in filters])          # (n_filters, n)
    idx = np.argmin(mat, axis=0)
    yfp = np.array([filters[i] for i in idx])
    yNp = np.clip(mat[idx, np.arange(n)].round().astype(int), 8, 4096)
    return yfp, yNp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(BASE, "dataset_pathA_v5_dual_oracle.csv"))
    args = parser.parse_args()
    t0 = time.time()

    print("EGP analytic-CF sanity check (H1' contingency):", flush=True)
    bs, fft, err = egp_self_test()
    assert err < 1e-6, f"repaired EGP fails the BS-limit check: err={err:.3e}"
    print(f"  BS {bs:.7f} vs damped-FFT {fft:.7f}  abs err {err:.3e}  PASS", flush=True)

    df = pd.read_csv(args.csv)
    for col in FEATS:
        assert col in df.columns, f"missing feature column {col}"
    df = df[df[LABEL_N] > 0].reset_index(drop=True)
    print(f"\nLoaded {len(df)} rows from {os.path.basename(args.csv)}; "
          f"features {FEATS}; quantile {QUANTILE}.", flush=True)

    out_path = os.path.join(BASE, "ml_pathA_h1prime.csv")
    rows = []
    done_seeds = set()
    if os.path.exists(out_path):
        prev = pd.read_csv(out_path)
        rows = prev.to_dict("records")
        done_seeds = set(prev["seed"].astype(int))
        print(f"resuming: seeds already done {sorted(done_seeds)}", flush=True)
    print(f"{'seed':>9} {'VG':>7} {'CGMY':>7} {'NIG':>7} {'mean':>7}", flush=True)
    for seed in SEEDS:
        if seed in done_seeds:
            continue
        fold = {}
        for ho in ("VG", "CGMY", "NIG"):
            tr = df[df["model"] != ho]
            te = df[df["model"] == ho].reset_index(drop=True)
            regs = fit_per_filter(tr, seed)
            yfp, yNp = predict_h1prime(regs, te[FEATS].to_numpy())
            res = eval_method("H1prime", yfp, yNp,
                              te[LABEL_F].to_numpy(), te[LABEL_N].to_numpy(),
                              te, te["ref_price"].to_numpy(), TOL)
            fold[ho] = res["within_tol_frac"] * 100
        mean = float(np.mean(list(fold.values())))
        print(f"{seed:>9} {fold['VG']:>6.1f}% {fold['CGMY']:>6.1f}% "
              f"{fold['NIG']:>6.1f}% {mean:>6.1f}%", flush=True)
        rows.append({"seed": seed, **fold, "mean": mean})
        pd.DataFrame(rows).to_csv(out_path, index=False)   # checkpoint per seed

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)

    # Comparator panel, headline seed only (compute-bounded; declared in advance).
    seed = SEEDS[0]
    panel = []
    for ho in ("VG", "CGMY", "NIG"):
        tr = df[df["model"] != ho]
        te = df[df["model"] == ho].reset_index(drop=True)
        ref = te["ref_price"].to_numpy()
        yf_te = te[LABEL_F].to_numpy(); yN_te = te[LABEL_N].to_numpy()
        yf_tr = tr[LABEL_F].to_numpy(); yN_tr = tr[LABEL_N].to_numpy()

        best_fixed = pd.Series(yf_tr).value_counts().idxmax()
        for name, yfp, yNp in [
            ("single-best-fixed", np.full(len(te), best_fixed),
             np.full(len(te), int(np.median(yN_tr)))),
            ("no-filter+medianN", np.full(len(te), "none"),
             np.full(len(te), int(np.median(yN_tr[yf_tr == "none"])))),
            ("oracle", yf_te.copy(), yN_te.copy()),
        ]:
            r = eval_method(name, yfp, yNp, yf_te, yN_te, te, ref, TOL)
            panel.append({"fold": ho, **r})

        knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1)
        knn.fit(tr[FEATS].to_numpy(), yf_tr)
        r = eval_method("1-NN", knn.predict(te[FEATS].to_numpy()),
                        np.full(len(te), int(np.median(yN_tr))),
                        yf_te, yN_te, te, ref, TOL)
        panel.append({"fold": ho, **r})

        r = eval_egp(te, ref, TOL)
        panel.append({"fold": ho, **r})

    pd.DataFrame(panel).to_csv(os.path.join(BASE, "ml_pathA_h1prime_panel.csv"), index=False)

    print("\n" + "=" * 64)
    m_mean, m_min = out["mean"].mean(), out["mean"].min()
    if m_mean >= 72.0:
        verdict = "CONFIRMED (>= 72.0)"
    elif m_mean >= 70.0:
        verdict = "TIE [70.0, 72.0)"
    else:
        verdict = "REFUTED (< 70.0)"
    print(f"H1' six-seed LOFO mean {m_mean:.1f}% (min {m_min:.1f}%) -> {verdict}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
