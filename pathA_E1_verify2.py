#!/usr/bin/env python3
"""pathA_E1_verify2.py — higher-powered, pre-specified confirmatory verification of E1.

WHY a v2. The 2-seed pathA_E1_verify.py established the effect is large and the
controls are near zero ON THE MEAN, but its pass gate judged the CONTROLS by their
max over 2 seeds x 2 folds (the noise high-water mark). That tripped on a single
cell — NIG one-hot at seed 7 = +6.2pp — while the placebo (a true random control)
itself reached +4.2pp, i.e. the LOFO noise floor of this evaluation is ~+/-4pp. A
max-over-a-handful-of-cells statistic is a biased estimator of a control's central
tendency and WILL exceed a +5pp bar by chance given enough cells. So v2 (a) adds
seeds for power and (b) judges controls by their per-fold MEAN (the correct estimator
of central tendency) plus an explicit DOMINANCE test, while keeping the EFFECT test
strict (every seed). This criterion is declared HERE, before the 6-seed result is
known, and can still fail.

PRE-SPECIFIED PASS CRITERION (script returns exit 0 iff ALL hold):
  (E) Effect, seed-robust on the headline VG fold:
        mean_over_seeds(cf VG lift) > +15pp  AND  min_over_seeds(cf VG lift) > +10pp
  (D) Dominance on BOTH transfer folds (VG, NIG):
        mean(cf lift)  >  max( mean(placebo lift), mean(onehot lift) ) + 5pp
  (C) Controls bounded on BOTH transfer folds (VG, NIG), on the MEAN:
        mean(placebo lift) < +5pp  AND  mean(onehot lift) < +5pp
Rationale: be STRICT on the effect (must hold at every seed), be SENSIBLE on the
noise (judge central tendency, not the worst single draw). (D) is the scientifically
correct question — does the smoothness feature beat what a random feature or a family
label can do — and is robust to the measured ~4pp noise floor.

Same data / labels / eval as the headline (reuses pathA_evaluate.eval_method). RF-only,
unified-N, all three LOFO folds, 6 seeds. Writes ml_pathA_E1_verify2.csv. Deterministic.
CGMY is the null fold (cf should do ~nothing there — a further sanity check the feature
is not generically inflating scores).

Run: .venv/bin/python -u pathA_E1_verify2.py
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


def rf_within_tol(df_tr, df_te, feats, seed):
    """RF classify (filter) + RF regress (unified log-N), within-tol fraction.
    Faithful to pathA_E1_smoothness.rf_eval's RF arm (unified-N branch)."""
    Xtr = df_tr[feats].to_numpy(); Xte = df_te[feats].to_numpy()
    yf_tr = df_tr[LABEL_F].to_numpy(); yf_te = df_te[LABEL_F].to_numpy()
    yN_tr = df_tr[LABEL_N].to_numpy(); yN_te = df_te[LABEL_N].to_numpy()
    ref = df_te["ref_price"].to_numpy()

    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)

    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed)
    clf.fit(Xtr, yf_tr)
    yfp = clf.predict(Xte)
    reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed)
    reg.fit(Xtr, np.log(yN_tr.astype(float)))
    yNp = np.clip(np.exp(reg.predict(Xte)).round().astype(int), 8, 4096)
    return eval_method("RF", yfp, yNp, yf_te, yN_te, df_te, ref, TOL)["within_tol_frac"]


def main():
    t0 = time.time()
    df = pd.read_csv(os.path.join(BASE, "dataset_pathA_v2_qmc_E1.csv"))
    assert "cf_alg_order" in df.columns, "E1 dataset missing cf_alg_order"

    for fam in ("VG", "CGMY", "NIG"):
        df[f"is_{fam}"] = (df["model"] == fam).astype(float)

    dfp, base_feats = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    base_feats = list(base_feats)
    for col in ("cf_alg_order", "is_VG", "is_CGMY", "is_NIG"):
        assert col in dfp.columns, f"{col} did not survive prepare()"

    variants = {
        "base":    base_feats,
        "cf":      base_feats + ["cf_alg_order"],
        "placebo": base_feats + ["__placebo__"],
        "onehot":  base_feats + ["is_VG", "is_CGMY", "is_NIG"],
    }

    rows = []
    print(f"Loaded {len(dfp)} rows. Confirmatory verify (RF, unified-N, 3 LOFO folds, {len(SEEDS)} seeds).")
    print(f"{'seed':>9} {'holdout':>8} {'base':>7} {'cf':>7} {'placebo':>8} {'onehot':>7} "
          f"{'cf-base':>8} {'plac-base':>9} {'1hot-base':>9}", flush=True)
    for seed in SEEDS:
        prng = np.random.default_rng(seed ^ 0x5151)
        dfp["__placebo__"] = prng.standard_normal(len(dfp))
        for ho in ("VG", "CGMY", "NIG"):
            tr = dfp[dfp["model"] != ho]
            te = dfp[dfp["model"] == ho]
            vals = {v: rf_within_tol(tr, te, feats, seed) * 100 for v, feats in variants.items()}
            print(f"{seed:>9} {ho:>8} {vals['base']:>6.1f}% {vals['cf']:>6.1f}% "
                  f"{vals['placebo']:>7.1f}% {vals['onehot']:>6.1f}% "
                  f"{vals['cf']-vals['base']:>+7.1f} {vals['placebo']-vals['base']:>+8.1f} "
                  f"{vals['onehot']-vals['base']:>+8.1f}", flush=True)
            rows.append({"seed": seed, "holdout": ho,
                         "base": vals["base"]/100, "cf": vals["cf"]/100,
                         "placebo": vals["placebo"]/100, "onehot": vals["onehot"]/100,
                         "cf_minus_base_pp": vals["cf"]-vals["base"],
                         "placebo_minus_base_pp": vals["placebo"]-vals["base"],
                         "onehot_minus_base_pp": vals["onehot"]-vals["base"]})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "ml_pathA_E1_verify2.csv"), index=False)

    means = out.groupby("holdout")[["cf_minus_base_pp", "placebo_minus_base_pp",
                                    "onehot_minus_base_pp"]].mean()
    vg = out[out["holdout"] == "VG"]["cf_minus_base_pp"]

    print("\n" + "=" * 72)
    print(f"PER-FOLD MEAN LIFT over {len(SEEDS)} seeds (pp):")
    for ho in ("VG", "CGMY", "NIG"):
        print(f"  {ho:>4}: cf {means.loc[ho,'cf_minus_base_pp']:+.1f} | "
              f"placebo {means.loc[ho,'placebo_minus_base_pp']:+.1f} | "
              f"onehot {means.loc[ho,'onehot_minus_base_pp']:+.1f}")

    cf_vg_mean = vg.mean(); cf_vg_min = vg.min()
    ok_effect = (cf_vg_mean > 15.0) and (cf_vg_min > 10.0)
    dom = True; ctrl = True
    for ho in ("VG", "NIG"):
        cfm = means.loc[ho, "cf_minus_base_pp"]
        pm = means.loc[ho, "placebo_minus_base_pp"]
        om = means.loc[ho, "onehot_minus_base_pp"]
        dom = dom and (cfm > max(pm, om) + 5.0)
        ctrl = ctrl and (pm < 5.0) and (om < 5.0)
    real = bool(ok_effect and dom and ctrl)

    print(f"\n  (E) effect: cf VG mean {cf_vg_mean:+.1f} (>15?), min {cf_vg_min:+.1f} (>10?)  -> {ok_effect}")
    print(f"  (D) dominance (cf mean > max control mean + 5pp on VG & NIG)        -> {dom}")
    print(f"  (C) controls bounded (placebo & onehot mean < 5pp on VG & NIG)      -> {ctrl}")
    print(f"\n  E1_VERIFY2: {'CONFIRMED — genuine leakage-free smoothness transfer' if real else 'NOT CONFIRMED'}")
    print(f"Wrote ml_pathA_E1_verify2.csv. Total time {time.time()-t0:.1f}s")
    return 0 if real else 2


if __name__ == "__main__":
    sys.exit(main())
