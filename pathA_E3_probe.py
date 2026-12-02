#!/usr/bin/env python3
"""pathA_E3_probe.py — train-on-ONE-family, test-on-the-other-TWO transfer probe.

WHY (stretch / robustness, NOT a new hypothesis test). E2 showed that LOFO
cross-family transfer (train on TWO families, hold out ONE) is recoverable once
the family-specific decay_exponent is dropped. E3 asks a STRICTER question with
the SAME verified data and pipeline: if the model sees only ONE family in
training, how well does it transfer to the other two? This is a generalization
stress test, not a rescue. It can only weaken or qualify the E2 story, never
inflate it.

PRE-SPECIFIED INTERPRETIVE FRAME (declared HERE, before the result is known):
We expect an ASYMMETRY consistent with the thesis's smoothness-class explanation:
  - Training on the genuinely non-smooth family (VG) should transfer REASONABLY to
    the two smooth families (CGMY, NIG), because a VG-trained model has already
    seen the hard, filter-hungry regime.
  - Training on a smooth family (NIG, the easiest, mostly wants no filter; or CGMY)
    should transfer POORLY to VG, because the model never saw a true cusp / the
    algebraic-decay regime — it cannot select a regularity class it has not seen.
If instead a single smooth family transfers well to VG, that would COUNT AGAINST
the smoothness-class narrative and must be reported as such. This script makes NO
pass/fail claim; it exits 0 on clean completion and the numbers are read honestly.

Configs (identical feature sets to E2, for a like-for-like comparison):
  base    = full feature set incl. the family-specific decay_exponent/2
  drop    = base minus {decay_exponent, decay_exponent2}  (the E2 'corrected' set)
  replace = drop + cf_alg_order  (the E2 family-agnostic substitute)

LEAKAGE NOTE (same guarantee as E2). With a single training family, every
held-out family's one-hot (model_*) and family-specific parameter columns are
CONSTANT in the training split (zero training signal) — exactly as in the
committed LOFO pipeline. The transferable features (T, K, moneyness, r, and for
'replace' the per-instance cf_alg_order) are family-agnostic by construction. No
held-out label or price is ever seen.

Reuses pathA_evaluate.prepare / eval_method and the RF setup verbatim from
pathA_E2_verify.py (RF-only, unified-N, TOL=1e-6). Deterministic.
Writes ml_pathA_E3_probe.csv (per seed x config x train_fam x test_fam).

Run: .venv/bin/python -u pathA_E3_probe.py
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
SEEDS = [20260513, 7, 101, 2027, 31337, 99]   # same 6 seeds as the E2 gate
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"
DROP = ("decay_exponent", "decay_exponent2")
FAMILIES = ("VG", "CGMY", "NIG")


def rf_within_tol(df_tr, df_te, feats, seed):
    """Identical to pathA_E2_verify.rf_within_tol (verified)."""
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
        "drop":    kept,
        "replace": kept + ["cf_alg_order"],
    }
    print(f"Loaded {len(dfp)} rows. E3 train-on-ONE / test-on-TWO probe "
          f"(RF, unified-N, {len(SEEDS)} seeds).")
    for f in FAMILIES:
        print(f"  n({f}) = {int((dfp['model'] == f).sum())}")
    print()

    rows = []
    hdr = f"{'seed':>9} {'config':>8} {'train':>6} {'->test':>7} {'within_tol':>11}"
    print(hdr, flush=True)
    for seed in SEEDS:
        for name, feats in configs.items():
            for tf in FAMILIES:
                tr = dfp[dfp["model"] == tf]
                for te_fam in FAMILIES:
                    if te_fam == tf:
                        continue
                    te = dfp[dfp["model"] == te_fam]
                    acc = rf_within_tol(tr, te, feats, seed) * 100
                    print(f"{seed:>9} {name:>8} {tf:>6} {te_fam:>7} {acc:>10.1f}%", flush=True)
                    rows.append({"seed": seed, "config": name, "train_fam": tf,
                                 "test_fam": te_fam, "within_tol": acc})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "ml_pathA_E3_probe.csv"), index=False)

    print("\n" + "=" * 72)
    print("MEAN over 6 seeds, per config | train_fam -> test_fam (within-tolerance %):")
    for name in ("base", "drop", "replace"):
        print(f"\n  [{name}]")
        sub = out[out["config"] == name]
        for tf in FAMILIES:
            parts = []
            for te_fam in FAMILIES:
                if te_fam == tf:
                    continue
                cell = sub[(sub["train_fam"] == tf) & (sub["test_fam"] == te_fam)]
                parts.append(f"{te_fam} {cell['within_tol'].mean():5.1f}%")
            two_mean = sub[sub["train_fam"] == tf]["within_tol"].mean()
            print(f"    train {tf:>4} -> " + " | ".join(parts) + f"   (two-fam mean {two_mean:5.1f}%)")

    # Descriptive asymmetry read (no pass/fail; just surfaces the headline contrast).
    def cell_mean(cfg, tf, te):
        s = out[(out["config"] == cfg) & (out["train_fam"] == tf) & (out["test_fam"] == te)]
        return float(s["within_tol"].mean())
    print("\nASYMMETRY READ (config 'drop' = E2-corrected feature set):")
    vg_to_smooth = np.mean([cell_mean("drop", "VG", "CGMY"), cell_mean("drop", "VG", "NIG")])
    smooth_to_vg = np.mean([cell_mean("drop", "CGMY", "VG"), cell_mean("drop", "NIG", "VG")])
    print(f"  train VG -> {{CGMY,NIG}} mean: {vg_to_smooth:5.1f}%   (hard family -> easy families)")
    print(f"  train {{CGMY,NIG}} -> VG mean: {smooth_to_vg:5.1f}%   (easy families -> hard family)")
    print(f"  expectation was hard->easy >> easy->hard; observed gap "
          f"{vg_to_smooth - smooth_to_vg:+.1f}pp.")

    print(f"\nWrote ml_pathA_E3_probe.csv. Total time {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
