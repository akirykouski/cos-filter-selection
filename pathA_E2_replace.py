#!/usr/bin/env python3
"""pathA_E2_replace.py — experiment E2: REPLACE vs ADD.

E1 showed that ADDING the leakage-free feature cf_alg_order on top of the full
feature set (which still includes the family-specific decay_exponent /
decay_exponent2) recovers VG-LOFO from 16.1% to 39.4%.

The thesis's mechanistic claim is that the FAMILY-SPECIFIC encoding of
decay_exponent (2T/nu for VG, Y for CGMY, a constant 1.0 for NIG; delta*T in
decay_exponent2) is the root cause of transfer failure. If that is right, then
REPLACING decay_exponent/decay_exponent2 with the family-agnostic cf_alg_order
should preserve (or even improve) the VG-LOFO recovery — you lose nothing
transferable by dropping a feature that cannot transfer, and you keep the
feature that can. This is the cleaner, more honest pipeline to recommend.

Configs (unified-N, RF, all three LOFO folds, headline seed):
  base    : full feature set (= E1 base; VG-LOFO 16.1%)
  add     : full + cf_alg_order (= E1 +smooth; VG-LOFO 39.4%)
  drop    : full minus {decay_exponent, decay_exponent2}   (isolate the removal)
  replace : full minus {decay_exponent, decay_exponent2} + cf_alg_order

Reuses pathA_evaluate.eval_method so numbers compare directly to the headline.
Writes ml_pathA_E2_replace.csv. Deterministic. Run: .venv/bin/python pathA_E2_replace.py
"""
from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from pathA_evaluate import prepare, eval_method

TOL = 1e-6
SEED = 20260513
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"
DROP = ("decay_exponent", "decay_exponent2")


def rf_within_tol(df_tr, df_te, feats):
    Xtr = df_tr[feats].to_numpy(); Xte = df_te[feats].to_numpy()
    yf_tr = df_tr[LABEL_F].to_numpy(); yf_te = df_te[LABEL_F].to_numpy()
    yN_tr = df_tr[LABEL_N].to_numpy(); yN_te = df_te[LABEL_N].to_numpy()
    ref = df_te["ref_price"].to_numpy()
    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED)
    clf.fit(Xtr, yf_tr); yfp = clf.predict(Xte)
    reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED)
    reg.fit(Xtr, np.log(yN_tr.astype(float)))
    yNp = np.clip(np.exp(reg.predict(Xte)).round().astype(int), 8, 4096)
    return eval_method("RF", yfp, yNp, yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]


def main():
    t0 = time.time()
    df = pd.read_csv("dataset_pathA_v2_qmc_E1.csv")
    assert "cf_alg_order" in df.columns
    dfp, base_feats = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    base_feats = list(base_feats)
    for d in DROP:
        assert d in base_feats, f"{d} not in base_feats {base_feats} — cannot run the replace ablation"
    kept = [f for f in base_feats if f not in DROP]
    configs = {
        "base":    base_feats,
        "add":     base_feats + ["cf_alg_order"],
        "drop":    kept,
        "replace": kept + ["cf_alg_order"],
    }
    print(f"Loaded {len(dfp)} rows. base_feats={base_feats}")
    print(f"dropped={list(DROP)}  ->  replace config has {len(configs['replace'])} feats\n")

    rows = []
    print(f"{'config':<9} {'VG':>7} {'CGMY':>7} {'NIG':>7} {'mean':>7}")
    for name, feats in configs.items():
        fold = {}
        for ho in ("VG", "CGMY", "NIG"):
            tr = dfp[dfp["model"] != ho]; te = dfp[dfp["model"] == ho]
            fold[ho] = rf_within_tol(tr, te, feats) * 100
        mean = np.mean(list(fold.values()))
        print(f"{name:<9} {fold['VG']:>6.1f}% {fold['CGMY']:>6.1f}% {fold['NIG']:>6.1f}% {mean:>6.1f}%")
        rows.append({"config": name, "VG": fold["VG"]/100, "CGMY": fold["CGMY"]/100,
                     "NIG": fold["NIG"]/100, "mean": mean/100})

    out = pd.DataFrame(rows); out.to_csv("ml_pathA_E2_replace.csv", index=False)
    g = {r["config"]: r for r in rows}
    vg_base, vg_add, vg_repl = g["base"]["VG"]*100, g["add"]["VG"]*100, g["replace"]["VG"]*100
    print("\n" + "=" * 60)
    print("E2 MECHANISM TEST (VG-LOFO, unified-N):")
    print(f"  base {vg_base:.1f}%  ->  add {vg_add:.1f}%  ->  replace {vg_repl:.1f}%")
    # Mechanism confirmed if REPLACE keeps most of ADD's recovery (>= add - 5pp)
    # while removing the non-transferable family-specific feature.
    confirmed = vg_repl >= (vg_add - 5.0) and vg_repl > (vg_base + 10.0)
    print(f"  mechanism {'CONFIRMED' if confirmed else 'NOT confirmed'}: "
          f"replace {'preserves' if confirmed else 'does NOT preserve'} the recovery "
          f"after dropping decay_exponent/decay_exponent2.")
    print(f"Wrote ml_pathA_E2_replace.csv. Total time {time.time()-t0:.1f}s")
    return 0 if confirmed else 2


if __name__ == "__main__":
    sys.exit(main())
