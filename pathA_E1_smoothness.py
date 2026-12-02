#!/usr/bin/env python3
"""pathA_E1_smoothness.py — experiment E1.

Tests whether a *leakage-free* density-smoothness feature recovers the VG
LOFO collapse (16.1% unified / 2.4% per-filter-N at tol 1e-6).

The feature `cf_alg_order` is the high-frequency algebraic decay order of
|phi(u)|, estimated by the SAME numerical procedure for every instance,
regardless of family (no family label, no family-specific closed form). It
encodes the density's smoothness class — the very thing that distinguishes VG's
cusp regime from CGMY/NIG — on a single comparable scale across families. The
existing decay_exponent does NOT: it is 2T/nu for VG but Y / delta*T for the
others, so its meaning (and scale) is family-dependent and cannot transfer.

Design: internal A/B. For RF (the pre-registered model) we run LOFO + a random
75/25 split twice — once on the headline feature set, once on that set PLUS
cf_alg_order — at fixed seed/data, in both unified-N and per-filter-N modes, and
report the delta. Reuses pathA_evaluate's eval_method / regressors verbatim so
numbers are directly comparable to the headline. Writes a NEW dataset file;
the original dataset_pathA_v2_qmc.csv is never modified.

Run: .venv/bin/python pathA_E1_smoothness.py
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from cos_filters import VGParams, CGMYParams, NIGParams, vg_chf, cgmy_chf, nig_chf
from pathA_evaluate import (
    prepare, eval_method, fit_per_filter_N, predict_per_filter_N,
)

TOL = 1e-6
SEED = 20260513          # same seed as the headline run
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"

U = np.linspace(40.0, 400.0, 60)
LOGU = np.log(U)
_A = np.vstack([LOGU, np.ones_like(LOGU)]).T


def alg_order(chf):
    val = np.maximum(np.abs(chf(U)), 1e-300)
    slope, _ = np.linalg.lstsq(_A, np.log(val), rcond=None)[0]
    return float(np.clip(-slope, 0.0, 1e3))


def row_chf(row):
    m = row["model"]; T, r = float(row["T"]), float(row["r"])
    if m == "VG":
        p = VGParams(sigma=float(row["vg_sigma"]), nu=float(row["vg_nu"]), theta=float(row["vg_theta"]))
        return lambda u: vg_chf(u, T, p, r, 0.0)
    if m == "CGMY":
        p = CGMYParams(C=float(row["cgmy_C"]), G=float(row["cgmy_G"]), M=float(row["cgmy_M"]), Y=float(row["cgmy_Y"]))
        return lambda u: cgmy_chf(u, T, p, r, 0.0)
    if m == "NIG":
        p = NIGParams(alpha=float(row["nig_alpha"]), beta=float(row["nig_beta"]), delta=float(row["nig_delta"]))
        return lambda u: nig_chf(u, T, p, r, 0.0)
    raise ValueError(m)


def add_feature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cf_alg_order"] = [alg_order(row_chf(r)) for _, r in df.iterrows()]
    return df


def rf_eval(df_tr, df_te, feats, per_filter):
    """RF + the three reference baselines, faithful to pathA_evaluate.run_split."""
    Xtr = df_tr[feats].to_numpy(); Xte = df_te[feats].to_numpy()
    yf_tr = df_tr[LABEL_F].to_numpy(); yf_te = df_te[LABEL_F].to_numpy()
    yN_tr = df_tr[LABEL_N].to_numpy(); yN_te = df_te[LABEL_N].to_numpy()
    ref = df_te["ref_price"].to_numpy()

    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)

    out = {}
    # no-filter + median N
    median_N_none = int(np.median(yN_tr[yf_tr == "none"])) if (yf_tr == "none").any() else int(np.median(yN_tr))
    out["no-filter"] = eval_method("no-filter", np.array(["none"] * len(yf_te)),
                                    np.full(len(yN_te), median_N_none, int),
                                    yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]
    # single best fixed
    best_fixed = pd.Series(yf_tr).value_counts().idxmax()
    out["single-best-fixed"] = eval_method("sbf", np.array([best_fixed] * len(yf_te)),
                                            np.full(len(yN_te), int(np.median(yN_tr)), int),
                                            yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]
    # oracle
    out["oracle"] = eval_method("oracle", yf_te.copy(), yN_te.copy(),
                                yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]

    # RF
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, yf_tr)
    yfp = clf.predict(Xte)
    global_reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED)
    global_reg.fit(Xtr, np.log(yN_tr.astype(float)))
    if per_filter:
        reg = fit_per_filter_N(Xtr, yf_tr, yN_tr, SEED)
        yNp = predict_per_filter_N(reg, Xte, yfp, global_reg)
    else:
        yNp = np.clip(np.exp(global_reg.predict(Xte)).round().astype(int), 8, 4096)
    out["RF"] = eval_method("RF", yfp, yNp, yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]
    return out


def run_all(df, feats, per_filter):
    """random 75/25 + 3 LOFO folds; return dict of dicts."""
    res = {}
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(df)); rng.shuffle(idx)
    cut = int(0.75 * len(df))
    res["random"] = rf_eval(df.iloc[idx[:cut]], df.iloc[idx[cut:]], feats, per_filter)
    for ho in ("VG", "CGMY", "NIG"):
        tr = df[df["model"] != ho].reset_index(drop=True)
        te = df[df["model"] == ho].reset_index(drop=True)
        res[f"LOFO_{ho}"] = rf_eval(tr, te, feats, per_filter)
    return res


def main():
    t0 = time.time()
    raw = pd.read_csv("dataset_pathA_v2_qmc.csv")
    print(f"Loaded {len(raw)} rows; computing cf_alg_order for all instances ...")
    df = add_feature(raw)
    df.to_csv("dataset_pathA_v2_qmc_E1.csv", index=False)
    print("Wrote dataset_pathA_v2_qmc_E1.csv (original untouched).")
    for fam in ("VG", "CGMY", "NIG"):
        s = df.loc[df.model == fam, "cf_alg_order"]
        print(f"  {fam}: cf_alg_order median={s.median():.2f} p5={s.quantile(.05):.2f} p95={s.quantile(.95):.2f}")

    dfp, base_feats = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    feats_base = [f for f in base_feats]
    feats_e1 = feats_base + ["cf_alg_order"]
    print(f"\nbase feats ({len(feats_base)}): {feats_base}")
    print(f"+smooth   ({len(feats_e1)}): adds cf_alg_order")

    rows = []
    for mode_name, per_filter in [("unified-N", False), ("per-filter-N", True)]:
        base = run_all(dfp, feats_base, per_filter)
        e1 = run_all(dfp, feats_e1, per_filter)
        print("\n" + "=" * 78)
        print(f"MODE: {mode_name}   (RF within-tol at tol=1e-6; seed={SEED})")
        print("=" * 78)
        print(f"{'split':<12} {'RF base':>9} {'RF +smooth':>11} {'delta':>8} "
              f"{'sbf':>7} {'no-filt':>8} {'oracle':>7}")
        for split in ("random", "LOFO_VG", "LOFO_CGMY", "LOFO_NIG"):
            b = base[split]["RF"] * 100; e = e1[split]["RF"] * 100
            sbf = base[split]["single-best-fixed"] * 100
            nof = base[split]["no-filter"] * 100
            orc = base[split]["oracle"] * 100
            print(f"{split:<12} {b:>8.1f}% {e:>10.1f}% {e-b:>+7.1f} "
                  f"{sbf:>6.1f}% {nof:>7.1f}% {orc:>6.1f}%")
            rows.append({"mode": mode_name, "split": split, "RF_base": b/100,
                         "RF_smooth": e/100, "delta_pp": e - b,
                         "single_best_fixed": sbf/100, "no_filter": nof/100,
                         "oracle": orc/100})
        lofo_base = np.mean([base[f"LOFO_{m}"]["RF"] for m in ("VG", "CGMY", "NIG")]) * 100
        lofo_e1 = np.mean([e1[f"LOFO_{m}"]["RF"] for m in ("VG", "CGMY", "NIG")]) * 100
        print(f"{'LOFO mean':<12} {lofo_base:>8.1f}% {lofo_e1:>10.1f}% {lofo_e1-lofo_base:>+7.1f}  "
              f"(H1 threshold 75.0%)")
        rows.append({"mode": mode_name, "split": "LOFO_mean", "RF_base": lofo_base/100,
                     "RF_smooth": lofo_e1/100, "delta_pp": lofo_e1 - lofo_base,
                     "single_best_fixed": np.nan, "no_filter": np.nan, "oracle": np.nan})

    pd.DataFrame(rows).to_csv("ml_pathA_E1_headline.csv", index=False)
    print(f"\nWrote ml_pathA_E1_headline.csv. Total time {time.time()-t0:.1f}s")

    # Verdict line
    e1df = pd.DataFrame(rows)
    vg_uni = e1df[(e1df["mode"] == "unified-N") & (e1df["split"] == "LOFO_VG")]
    vg_pf = e1df[(e1df["mode"] == "per-filter-N") & (e1df["split"] == "LOFO_VG")]
    print("\nE1 VERDICT INPUTS:")
    print(f"  VG-LOFO unified:      {vg_uni['RF_base'].iloc[0]*100:.1f}% -> {vg_uni['RF_smooth'].iloc[0]*100:.1f}%  (delta {vg_uni['delta_pp'].iloc[0]:+.1f}pp)")
    print(f"  VG-LOFO per-filter-N: {vg_pf['RF_base'].iloc[0]*100:.1f}% -> {vg_pf['RF_smooth'].iloc[0]*100:.1f}%  (delta {vg_pf['delta_pp'].iloc[0]:+.1f}pp)")
    print("  PASS-positive iff VG improves >+10pp without leakage; clean negative is also a logged result.")


if __name__ == "__main__":
    main()
