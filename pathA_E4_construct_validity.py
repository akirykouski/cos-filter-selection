#!/usr/bin/env python3
"""pathA_E4_construct_validity.py -- experiment E4.

Construct-validity probe for the family-agnostic smoothness feature
`cf_alg_order` introduced in E1/E2. The thesis Sec 4.8 lists this probe as
DESIGNED BUT NOT RUN ("correlating the engineered features against an analytic
or numerically reconstructed smoothness index"). E4 RUNS it.

The estimator used here is IDENTICAL to the one E1/E2 use: the exact
`alg_order()` and `row_chf()` from pathA_E1_smoothness.py, the same band
U = linspace(40, 400, 60), the same clip(-slope, 0, 1e3). It is imported, not
re-invented, so the probe is valid: it measures the SAME procedure that the ML
pipeline consumes.

Analyses (all report Spearman rho + Pearson r, with n):
  A. VG measurement validity: cf_alg_order vs the analytic order 2T/nu.
  B. Predictive validity: per family, cf_alg_order vs difficulty (best_N_tol6,
     and none_N where finite). Smoother -> smaller N -> expect NEGATIVE rho.
  C. Cross-family smoothness ordering (median/IQR, fraction clipped at 1e3).
  D. Not-a-family-proxy: single-feature classifier (model ~ cf_alg_order),
     5-fold CV accuracy vs majority baseline; pairwise IQR overlap.
  E. (CGMY) descriptive: cf_alg_order vs cgmy_Y and vs cgmy_Y*T.

PRE-REGISTERED PASS CRITERION (hard-coded BELOW, printed before computing):
  PASS iff  (A) VG Spearman(cf_alg_order, 2T/nu) >= 0.90
       AND  (B) VG Spearman(cf_alg_order, best_N_tol6) <= -0.20
  -> "E4 VERDICT: PASS", sys.exit(0); else FAIL with actual values, sys.exit(1).
  C/D/E are descriptive and do NOT gate, but are printed and honest.

Run: .venv/bin/python pathA_E4_construct_validity.py
"""
from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

# Import the EXACT estimator E1/E2 use -- do NOT re-invent it.
from pathA_E1_smoothness import alg_order, row_chf, U  # noqa: F401  (U for provenance)

SEED = 20260513  # repo seed
DATA = "dataset_pathA_v2_qmc.csv"
OUT_INSTANCE = "ml_pathA_E4_construct.csv"
OUT_SUMMARY = "ml_pathA_E4_summary.csv"

# Pre-registered thresholds (hard-coded; printed before any statistic).
PASS_A_MIN = 0.90    # VG Spearman(cf_alg_order, 2T/nu) >= this
PASS_B_MAX = -0.20   # VG Spearman(cf_alg_order, best_N_tol6) <= this


def corr_block(x, y):
    """Return (n, spearman_rho, spearman_p, pearson_r, pearson_p) on finite pairs."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    n = int(m.sum())
    if n < 3:
        return n, np.nan, np.nan, np.nan, np.nan
    sp = stats.spearmanr(x[m], y[m])
    pr = stats.pearsonr(x[m], y[m])
    return n, float(sp.statistic), float(sp.pvalue), float(pr.statistic), float(pr.pvalue)


def main():
    t0 = time.time()
    raw = pd.read_csv(DATA)
    print("=" * 78)
    print("E4 -- construct validity of cf_alg_order")
    print("=" * 78)
    print(f"Loaded {len(raw)} rows from {DATA}")
    print(f"  family counts: " + ", ".join(f"{k}={v}" for k, v in raw['model'].value_counts().items()))
    print(f"Estimator band U = [{U.min():.0f}, {U.max():.0f}] with {len(U)} points "
          f"(imported verbatim from pathA_E1_smoothness).")
    print("\nPRE-REGISTERED PASS CRITERION (fixed before computing):")
    print(f"  (A) VG Spearman(cf_alg_order, 2T/nu)        >= {PASS_A_MIN:+.2f}")
    print(f"  (B) VG Spearman(cf_alg_order, best_N_tol6)  <= {PASS_B_MAX:+.2f}")
    print("  C/D/E are descriptive only (do not gate).")

    # ---- 1. cf_alg_order, computed identically for all families ----
    print(f"\nComputing cf_alg_order for all {len(raw)} instances (E1 estimator) ...")
    df = raw.copy()
    df["cf_alg_order"] = [alg_order(row_chf(r)) for _, r in df.iterrows()]

    # Cross-check against the precomputed E1 dataset if present (sanity, not gating).
    try:
        e1 = pd.read_csv("dataset_pathA_v2_qmc_E1.csv")
        if "cf_alg_order" in e1.columns and len(e1) == len(df):
            md = float(np.max(np.abs(e1["cf_alg_order"].to_numpy() - df["cf_alg_order"].to_numpy())))
            print(f"  sanity: max |cf_alg_order - E1 file| = {md:.3e} (should be ~0)")
    except FileNotFoundError:
        pass

    # ---- 2. analytic ground truth ----
    T = df["T"].astype(float).to_numpy()
    df["alg_order_analytic"] = np.nan
    is_vg = df["model"] == "VG"
    df.loc[is_vg, "alg_order_analytic"] = 2.0 * T[is_vg.to_numpy()] / df.loc[is_vg, "vg_nu"].astype(float)
    # CGMY/NIG: no finite algebraic order (chf decays super-polynomially) -> +inf.
    df.loc[df["model"] == "CGMY", "alg_order_analytic"] = np.inf
    df.loc[df["model"] == "NIG", "alg_order_analytic"] = np.inf
    # effective rate drivers for the C^inf families (descriptive)
    df["cgmy_rate_driver"] = np.where(df["model"] == "CGMY",
                                      df["cgmy_Y"].astype(float) * T, np.nan)
    df["nig_rate_driver"] = np.where(df["model"] == "NIG",
                                     df["nig_delta"].astype(float) * T, np.nan)

    # ---- 3. difficulty measures ----
    bestN = df["best_N_tol6"].astype(float).to_numpy()
    noneN = df["none_N"].astype(float).to_numpy()
    # none_N == -1 (and any <= 0) is the sentinel "no-filter never met tol" -> non-finite.
    n_none_drop = int((noneN <= 0).sum())
    noneN_clean = np.where(noneN > 0, noneN, np.nan)
    df["none_N_finite"] = noneN_clean
    print(f"\nDifficulty measures: best_N_tol6 (all {int(np.isfinite(bestN).sum())} finite); "
          f"none_N dropped {n_none_drop} non-finite/sentinel rows "
          f"({len(df) - n_none_drop} kept).")

    summary_rows = []

    def add(analysis, family, stat, value, n, note=""):
        summary_rows.append({"analysis": analysis, "family": family,
                             "statistic": stat, "value": value, "n": n, "note": note})

    # =================================================================
    # A. VG MEASUREMENT VALIDITY
    # =================================================================
    print("\n" + "-" * 78)
    print("A. VG MEASUREMENT VALIDITY: cf_alg_order vs analytic 2T/nu (VG only)")
    print("-" * 78)
    vg = df[is_vg]
    a_n, a_rho, a_rp, a_r, a_pp = corr_block(vg["cf_alg_order"], vg["alg_order_analytic"])
    relerr = np.abs(vg["cf_alg_order"].to_numpy() - vg["alg_order_analytic"].to_numpy()) \
        / np.maximum(np.abs(vg["alg_order_analytic"].to_numpy()), 1e-300)
    med_relerr = float(np.median(relerr))
    p90_relerr = float(np.quantile(relerr, 0.90))
    print(f"  n = {a_n}")
    print(f"  Spearman rho = {a_rho:+.4f}  (p = {a_rp:.2e})")
    print(f"  Pearson  r   = {a_r:+.4f}  (p = {a_pp:.2e})")
    print(f"  median rel err |cf - 2T/nu| / (2T/nu) = {med_relerr:.4%}   (p90 = {p90_relerr:.4%})")
    add("A_VG_measurement", "VG", "spearman_rho", a_rho, a_n)
    add("A_VG_measurement", "VG", "pearson_r", a_r, a_n)
    add("A_VG_measurement", "VG", "median_rel_err", med_relerr, a_n)

    # =================================================================
    # B. PREDICTIVE VALIDITY (per family): cf_alg_order vs difficulty
    # =================================================================
    print("\n" + "-" * 78)
    print("B. PREDICTIVE VALIDITY: cf_alg_order vs difficulty, per family")
    print("   (smoother = larger cf_alg_order should be EASIER = smaller N -> negative rho)")
    print("-" * 78)
    print(f"  {'family':<6} {'measure':<14} {'n':>6} {'spearman':>10} {'pearson':>10}")
    b_vg_bestN_rho = np.nan
    for fam in ("VG", "CGMY", "NIG"):
        sub = df[df["model"] == fam]
        for meas, col in (("best_N_tol6", "best_N_tol6"), ("none_N", "none_N_finite")):
            n, rho, rp, r, pp = corr_block(sub["cf_alg_order"], sub[col])
            print(f"  {fam:<6} {meas:<14} {n:>6} {rho:>+10.4f} {r:>+10.4f}")
            add("B_predictive", fam, f"spearman_{meas}", rho, n)
            add("B_predictive", fam, f"pearson_{meas}", r, n)
            if fam == "VG" and meas == "best_N_tol6":
                b_vg_bestN_rho = rho

    # =================================================================
    # C. CROSS-FAMILY SMOOTHNESS ORDERING
    # =================================================================
    print("\n" + "-" * 78)
    print("C. CROSS-FAMILY SMOOTHNESS ORDERING (cf_alg_order distribution)")
    print("   theory: VG roughest (smallest cf_alg_order); CGMY/NIG C^inf (much larger)")
    print("-" * 78)
    print(f"  {'family':<6} {'n':>6} {'median':>9} {'IQR(25-75)':>20} {'p5':>8} {'p95':>8} {'%clip@1e3':>10}")
    fam_median = {}
    for fam in ("VG", "CGMY", "NIG"):
        s = df.loc[df["model"] == fam, "cf_alg_order"]
        q25, q50, q75 = s.quantile(0.25), s.median(), s.quantile(0.75)
        p5, p95 = s.quantile(0.05), s.quantile(0.95)
        clip_frac = float((s >= 1e3 - 1e-6).mean())
        fam_median[fam] = float(q50)
        print(f"  {fam:<6} {len(s):>6} {q50:>9.3f} [{q25:>8.3f},{q75:>8.3f}] "
              f"{p5:>8.3f} {p95:>8.3f} {clip_frac:>9.2%}")
        add("C_ordering", fam, "median", float(q50), len(s),
            f"IQR=[{q25:.3f},{q75:.3f}] clip@1e3={clip_frac:.4f}")
    ordering_ok = fam_median["VG"] < fam_median["CGMY"] and fam_median["VG"] < fam_median["NIG"]
    print(f"  ordering VG < CGMY and VG < NIG : {ordering_ok} "
          f"(VG={fam_median['VG']:.2f}, CGMY={fam_median['CGMY']:.2f}, NIG={fam_median['NIG']:.2f})")

    # =================================================================
    # D. NOT-A-FAMILY-PROXY
    # =================================================================
    print("\n" + "-" * 78)
    print("D. NOT-A-FAMILY-PROXY: can cf_alg_order alone predict family?")
    print("-" * 78)
    Xf = df[["cf_alg_order"]].to_numpy()
    yf = df["model"].to_numpy()
    maj = df["model"].value_counts(normalize=True)
    majority_acc = float(maj.iloc[0])
    chance = 1.0 / 3.0
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    clf = DecisionTreeClassifier(random_state=SEED)  # unconstrained depth: most generous to "is a proxy"
    scores = cross_val_score(clf, Xf, yf, cv=skf, scoring="accuracy")
    cv_acc = float(scores.mean())
    cv_std = float(scores.std())
    # depth-1 stump too (a single threshold split) -- the strict "one value" reading
    clf1 = DecisionTreeClassifier(max_depth=1, random_state=SEED)
    cv_acc1 = float(cross_val_score(clf1, Xf, yf, cv=skf, scoring="accuracy").mean())
    print(f"  majority-class baseline accuracy = {majority_acc:.4f}  (chance = {chance:.4f})")
    print(f"  1-feature DecisionTree (full depth)  5-fold CV acc = {cv_acc:.4f} +/- {cv_std:.4f}")
    print(f"  1-feature DecisionTree (depth=1 stump) 5-fold CV acc = {cv_acc1:.4f}")
    print(f"  lift over majority (full tree) = {cv_acc - majority_acc:+.4f}")
    add("D_family_proxy", "all", "majority_baseline_acc", majority_acc, len(df))
    add("D_family_proxy", "all", "cv_acc_full_tree", cv_acc, len(df), f"std={cv_std:.4f}")
    add("D_family_proxy", "all", "cv_acc_depth1_stump", cv_acc1, len(df))

    # pairwise IQR overlap: fraction of family X instances inside family Y's IQR
    print("  pairwise IQR overlap (frac of row-family inside col-family's [Q25,Q75]):")
    fams = ("VG", "CGMY", "NIG")
    iqr = {f: (df.loc[df.model == f, "cf_alg_order"].quantile(0.25),
               df.loc[df.model == f, "cf_alg_order"].quantile(0.75)) for f in fams}
    header = "    " + "".join(f"{('in ' + f):>12}" for f in fams)
    print(header)
    for fx in fams:
        sx = df.loc[df.model == fx, "cf_alg_order"]
        cells = []
        for fy in fams:
            lo, hi = iqr[fy]
            frac = float(((sx >= lo) & (sx <= hi)).mean())
            cells.append(f"{frac:>12.2%}")
            if fx != fy:
                add("D_iqr_overlap", f"{fx}_in_{fy}", "frac", frac, len(sx))
        print(f"    {fx:<4}" + "".join(cells))
    # headline overlap the thesis claim references: VG inside CGMY IQR
    vg_in_cgmy = float(((df.loc[df.model == 'VG', 'cf_alg_order'] >= iqr['CGMY'][0]) &
                        (df.loc[df.model == 'VG', 'cf_alg_order'] <= iqr['CGMY'][1])).mean())
    print(f"  headline: fraction of VG with cf_alg_order in CGMY IQR = {vg_in_cgmy:.2%}")

    # =================================================================
    # E. (CGMY) descriptive: cf_alg_order vs cgmy_Y and cgmy_Y*T
    # =================================================================
    print("\n" + "-" * 78)
    print("E. CGMY descriptive: cf_alg_order vs cgmy_Y and vs cgmy_Y*T (effective driver)")
    print("-" * 78)
    cg = df[df["model"] == "CGMY"]
    for label, col in (("cgmy_Y", cg["cgmy_Y"].astype(float)),
                       ("cgmy_Y*T", cg["cgmy_rate_driver"])):
        n, rho, rp, r, pp = corr_block(cg["cf_alg_order"], col)
        print(f"  cf_alg_order vs {label:<10}  n={n:>5}  spearman={rho:+.4f}  pearson={r:+.4f}")
        add("E_cgmy_driver", "CGMY", f"spearman_vs_{label}", rho, n)
        add("E_cgmy_driver", "CGMY", f"pearson_vs_{label}", r, n)
    # NIG driver too (descriptive, mirrors E for completeness)
    ng = df[df["model"] == "NIG"]
    n, rho, rp, r, pp = corr_block(ng["cf_alg_order"], ng["nig_rate_driver"])
    print(f"  cf_alg_order vs nig_delta*T  n={n:>5}  spearman={rho:+.4f}  pearson={r:+.4f}")
    add("E_nig_driver", "NIG", "spearman_vs_delta*T", rho, n)
    add("E_nig_driver", "NIG", "pearson_vs_delta*T", r, n)

    # =================================================================
    # OUTPUT FILES
    # =================================================================
    inst = df[["model", "cf_alg_order", "alg_order_analytic",
               "best_N_tol6", "none_N", "none_N_finite",
               "cgmy_rate_driver", "nig_rate_driver"]].copy()
    inst.to_csv(OUT_INSTANCE, index=False)
    pd.DataFrame(summary_rows).to_csv(OUT_SUMMARY, index=False)
    print(f"\nWrote {OUT_INSTANCE} ({len(inst)} rows) and {OUT_SUMMARY} ({len(summary_rows)} rows).")

    # =================================================================
    # VERDICT (pre-registered)
    # =================================================================
    print("\n" + "=" * 78)
    print("E4 VERDICT INPUTS")
    print("=" * 78)
    print(f"  (A) VG Spearman(cf_alg_order, 2T/nu)       = {a_rho:+.4f}   "
          f"(threshold >= {PASS_A_MIN:+.2f})  -> {'OK' if a_rho >= PASS_A_MIN else 'FAIL'}")
    print(f"  (B) VG Spearman(cf_alg_order, best_N_tol6) = {b_vg_bestN_rho:+.4f}   "
          f"(threshold <= {PASS_B_MAX:+.2f})  -> {'OK' if b_vg_bestN_rho <= PASS_B_MAX else 'FAIL'}")
    cond_a = a_rho >= PASS_A_MIN
    cond_b = b_vg_bestN_rho <= PASS_B_MAX
    print(f"\n  Total time {time.time() - t0:.1f}s")
    if cond_a and cond_b:
        print("E4 VERDICT: PASS")
        sys.exit(0)
    else:
        reasons = []
        if not cond_a:
            reasons.append(f"A: VG Spearman(cf,2T/nu)={a_rho:+.4f} < {PASS_A_MIN:+.2f}")
        if not cond_b:
            reasons.append(f"B: VG Spearman(cf,best_N_tol6)={b_vg_bestN_rho:+.4f} > {PASS_B_MAX:+.2f}")
        print(f"E4 VERDICT: FAIL (criterion: {'; '.join(reasons)})")
        sys.exit(1)


if __name__ == "__main__":
    main()
