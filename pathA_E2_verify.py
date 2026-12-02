#!/usr/bin/env python3
"""pathA_E2_verify.py — higher-powered, pre-specified confirmatory verification of E2.

WHY a verify. pathA_E2_replace.py (single seed 20260513) showed something far
stronger than E1: simply DROPPING the family-specific decay_exponent /
decay_exponent2 lifts VG-LOFO from 16.1% to 85.8% and the LOFO mean from 53.0%
to 79.8% — ABOVE the 75% H1 bar. Replacing them with the family-agnostic
cf_alg_order gives VG 94.7% / mean 81.5%. If robust, this OVERTURNS the headline
"H1 falsified": the cross-family transfer failure was not fundamental, it was an
artifact of a feature whose meaning is family-specific (2T/nu for VG, Y for CGMY,
constant 1.0 for NIG). A model trained on two families learns a rule keyed to that
column's training-family meaning and MISAPPLIES it to the held-out family, so the
feature is actively HARMFUL to transfer. Remove it and the family-agnostic
difficulty coordinates (T, K, moneyness, r) carry the transfer.

A claim this consequential (it would flip the thesis conclusion) cannot rest on
one seed. This gate (a) repeats over 6 seeds for power and (b) judges by a STRICT,
PRE-SPECIFIED criterion declared HERE, before the 6-seed result is known, and it
can still fail.

PRE-SPECIFIED PASS CRITERION (script returns exit 0 iff ALL hold):
  For BOTH the 'drop' and 'replace' configs:
   (R) Recovery on the headline VG fold, seed-robust:
         mean_over_seeds(VG-LOFO) > 70%  AND  min_over_seeds(VG-LOFO) > 60%
   (H) H1 bar cleared on the LOFO mean, seed-robust:
         mean_over_seeds(mean-LOFO) >= 75%  AND  min_over_seeds(mean-LOFO) >= 73%
   (M) Margin over the single-best-fixed baseline (committed headline mean 57.0%):
         mean_over_seeds(mean-LOFO) - 57.0 >= 10pp
Rationale: STRICT on robustness (the VG recovery and the bar-crossing must hold at
EVERY seed, not just on average), and the bar (H) is exactly the pre-registered H1
threshold. (M) re-checks H1's second clause (margin over the naive baseline). If
the criterion fails but the VG recovery is large, E2 is reported as PARTIAL.

LEAKAGE NOTE (why this is not a cheat): in a LOFO fold the held-out family's
one-hot (model_VG/CGMY/NIG) and its family-specific parameter columns (vg_*,
cgmy_*, nig_*) are CONSTANT in the training split, so they carry zero training
signal and cannot transfer held-out information — exactly as in the original
committed pipeline. The ONLY change here vs the original H1 test is removing
decay_exponent/decay_exponent2; the remaining transferable features (T, K,
moneyness, r) are family-agnostic by construction. cf_alg_order is computed
identically for every instance from its own characteristic function. No held-out
label or price is ever seen.

Same data / labels / eval as the headline (reuses pathA_evaluate.eval_method).
RF-only, unified-N, all three LOFO folds, 6 seeds, configs base/add/drop/replace.
Writes ml_pathA_E2_verify.csv. Deterministic.

Run: .venv/bin/python -u pathA_E2_verify.py
"""
from __future__ import annotations

import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from pathA_evaluate import prepare, eval_method

BASE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6
SEEDS = [20260513, 7, 101, 2027, 31337, 99]   # headline seed + 5 independent seeds
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"
DROP = ("decay_exponent", "decay_exponent2")
SBF_MEAN = 57.0   # committed headline single-best-fixed LOFO mean (CGMY 70.3 / NIG 81.2 / VG 19.6)


def rf_within_tol(df_tr, df_te, feats, seed):
    Xtr = df_tr[feats].to_numpy(); Xte = df_te[feats].to_numpy()
    yf_tr = df_tr[LABEL_F].to_numpy(); yf_te = df_te[LABEL_F].to_numpy()
    yN_tr = df_tr[LABEL_N].to_numpy(); yN_te = df_te[LABEL_N].to_numpy()
    ref = df_te["ref_price"].to_numpy()
    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed)
    clf.fit(Xtr, yf_tr); yfp = clf.predict(Xte)
    reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
    reg.fit(Xtr, np.log(yN_tr.astype(float)))
    yNp = np.clip(np.exp(reg.predict(Xte)).round().astype(int), 8, 4096)
    return eval_method("RF", yfp, yNp, yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]


def main():
    t0 = time.time()
    df = pd.read_csv(os.path.join(BASE, "dataset_pathA_v2_qmc_E1.csv"))
    assert "cf_alg_order" in df.columns, "E1 dataset missing cf_alg_order"
    dfp, base_feats = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    base_feats = list(base_feats)
    for d in DROP:
        assert d in base_feats, f"{d} not in base_feats — cannot run the drop/replace ablation"
    kept = [f for f in base_feats if f not in DROP]
    configs = {
        "base":    base_feats,
        "add":     base_feats + ["cf_alg_order"],
        "drop":    kept,
        "replace": kept + ["cf_alg_order"],
    }
    print(f"Loaded {len(dfp)} rows. Confirmatory E2 verify (RF, unified-N, 3 LOFO folds, {len(SEEDS)} seeds).")
    print(f"base has {len(base_feats)} feats; dropped {list(DROP)}; replace has {len(configs['replace'])} feats.\n")

    rows = []
    hdr = f"{'seed':>9} {'config':>8} {'VG':>7} {'CGMY':>7} {'NIG':>7} {'mean':>7}"
    print(hdr, flush=True)
    for seed in SEEDS:
        for name, feats in configs.items():
            fold = {}
            for ho in ("VG", "CGMY", "NIG"):
                tr = dfp[dfp["model"] != ho]; te = dfp[dfp["model"] == ho]
                fold[ho] = rf_within_tol(tr, te, feats, seed) * 100
            mean = float(np.mean(list(fold.values())))
            print(f"{seed:>9} {name:>8} {fold['VG']:>6.1f}% {fold['CGMY']:>6.1f}% {fold['NIG']:>6.1f}% {mean:>6.1f}%",
                  flush=True)
            rows.append({"seed": seed, "config": name, "VG": fold["VG"], "CGMY": fold["CGMY"],
                         "NIG": fold["NIG"], "mean": mean})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "ml_pathA_E2_verify.csv"), index=False)

    print("\n" + "=" * 72)
    print(f"PER-CONFIG SUMMARY over {len(SEEDS)} seeds (VG-LOFO and mean-LOFO):")
    gate_pass = True
    detail = {}
    for name in ("base", "add", "drop", "replace"):
        sub = out[out["config"] == name]
        vg_mean = sub["VG"].mean(); vg_min = sub["VG"].min()
        m_mean = sub["mean"].mean(); m_min = sub["mean"].min()
        detail[name] = dict(vg_mean=vg_mean, vg_min=vg_min, m_mean=m_mean, m_min=m_min)
        print(f"  {name:>8}: VG mean {vg_mean:5.1f}% (min {vg_min:5.1f}%) | "
              f"mean-LOFO {m_mean:5.1f}% (min {m_min:5.1f}%)")

    print("\nGATE (must hold for BOTH 'drop' and 'replace'):")
    for name in ("drop", "replace"):
        d = detail[name]
        R = (d["vg_mean"] > 70.0) and (d["vg_min"] > 60.0)
        H = (d["m_mean"] >= 75.0) and (d["m_min"] >= 73.0)
        M = (d["m_mean"] - SBF_MEAN) >= 10.0
        ok = R and H and M
        gate_pass = gate_pass and ok
        print(f"  [{name}] (R) VG recovery mean>{70} & min>{60}: {R}  "
              f"(H) mean-LOFO mean>=75 & min>=73: {H}  "
              f"(M) margin over SBF(57.0)>=10: {M}  -> {'OK' if ok else 'FAIL'}")

    print(f"\n  E2_VERIFY: {'CONFIRMED — H1 is recoverable with a family-agnostic feature set' if gate_pass else 'NOT CONFIRMED (report PARTIAL)'}")
    print(f"Wrote ml_pathA_E2_verify.csv. Total time {time.time()-t0:.1f}s")
    return 0 if gate_pass else 2


if __name__ == "__main__":
    sys.exit(main())
