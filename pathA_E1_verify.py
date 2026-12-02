#!/usr/bin/env python3
"""pathA_E1_verify.py — adversarial verification of the E1 positive result.

E1 claimed: adding the leakage-free feature cf_alg_order lifts VG-LOFO from
16.1% to 39.4% (+23.3pp) and NIG-LOFO from 74.0% to 91.0% (+17.0pp), unified-N.

A hostile skeptic must rule out three non-results:
  (1) ANY extra feature helps   -> PLACEBO control: add a random N(0,1) feature.
       Expectation if E1 is real: ~0pp change on VG-LOFO.
  (2) cf_alg_order is just a covert FAMILY LABEL -> ONE-HOT control: add
       is_VG/is_CGMY/is_NIG. In LOFO the held-out family's indicator is never
       seen with a label in training, so a true label-proxy CANNOT transfer.
       Expectation if E1 is real: ~0pp change on the held-out fold (the one-hot
       cannot help), whereas cf_alg_order (a continuous shared physical property)
       DOES help -> this is the decisive discriminator.
  (3) SEED LUCK -> repeat at a second seed; the VG/NIG lift must persist.

Same data/labels/eval as the headline (reuses pathA_evaluate.eval_method). RF-only,
unified-N, all three LOFO folds. Writes ml_pathA_E1_verify.csv. Deterministic.

Run: .venv/bin/python pathA_E1_verify.py
"""
from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from pathA_evaluate import prepare, eval_method

TOL = 1e-6
SEEDS = [20260513, 7]          # headline seed + an independent second seed
LABEL_F = "best_filter_tol6"
LABEL_N = "best_N_tol6"


def rf_within_tol(df_tr, df_te, feats, seed):
    """RF classify (filter) + RF regress (unified N), return within-tol fraction.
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
    df = pd.read_csv("dataset_pathA_v2_qmc_E1.csv")   # already carries cf_alg_order
    assert "cf_alg_order" in df.columns, "E1 dataset missing cf_alg_order"

    # one-hot family indicators (deterministic)
    for fam in ("VG", "CGMY", "NIG"):
        df[f"is_{fam}"] = (df["model"] == fam).astype(float)

    # cf_alg_order (in the CSV) and the is_* indicators (added above) pass through
    # prepare untouched — verified in E1, where cf_alg_order added pre-prepare survived.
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
    print(f"Loaded {len(dfp)} rows. Verifying E1 (RF-only, unified-N, 3 LOFO folds, 2 seeds).")
    print(f"{'seed':>9} {'holdout':>8} {'base':>7} {'cf':>7} {'placebo':>8} {'onehot':>7} "
          f"{'cf-base':>8} {'plac-base':>9} {'1hot-base':>9}")
    for seed in SEEDS:
        # deterministic placebo, re-drawn per seed so it is genuinely uninformative
        prng = np.random.default_rng(seed ^ 0x5151)
        dfp["__placebo__"] = prng.standard_normal(len(dfp))
        for ho in ("VG", "CGMY", "NIG"):
            tr = dfp[dfp["model"] != ho]
            te = dfp[dfp["model"] == ho]
            vals = {v: rf_within_tol(tr, te, feats, seed) * 100 for v, feats in variants.items()}
            print(f"{seed:>9} {ho:>8} {vals['base']:>6.1f}% {vals['cf']:>6.1f}% "
                  f"{vals['placebo']:>7.1f}% {vals['onehot']:>6.1f}% "
                  f"{vals['cf']-vals['base']:>+7.1f} {vals['placebo']-vals['base']:>+8.1f} "
                  f"{vals['onehot']-vals['base']:>+8.1f}")
            rows.append({"seed": seed, "holdout": ho,
                         "base": vals["base"]/100, "cf": vals["cf"]/100,
                         "placebo": vals["placebo"]/100, "onehot": vals["onehot"]/100,
                         "cf_minus_base_pp": vals["cf"]-vals["base"],
                         "placebo_minus_base_pp": vals["placebo"]-vals["base"],
                         "onehot_minus_base_pp": vals["onehot"]-vals["base"]})

    out = pd.DataFrame(rows)
    out.to_csv("ml_pathA_E1_verify.csv", index=False)

    # Adjudicate the three skeptic questions on the two big movers (VG, NIG).
    print("\n" + "=" * 72)
    big = out[out["holdout"].isin(["VG", "NIG"])]
    cf_lift = big["cf_minus_base_pp"]
    plac_lift = big.groupby("holdout")["placebo_minus_base_pp"].mean()
    onehot_lift = big.groupby("holdout")["onehot_minus_base_pp"].mean()
    cf_by = big.groupby("holdout")["cf_minus_base_pp"].mean()
    print("VERDICT INPUTS (mean over both seeds):")
    for ho in ("VG", "NIG"):
        print(f"  {ho}: cf {cf_by[ho]:+.1f}pp | placebo {plac_lift[ho]:+.1f}pp | onehot {onehot_lift[ho]:+.1f}pp")
    # Pass criteria: cf lifts VG by >+10pp at BOTH seeds; placebo & onehot do NOT (<+5pp).
    vg = out[out["holdout"] == "VG"]
    cf_vg_min = vg["cf_minus_base_pp"].min()
    plac_max = big["placebo_minus_base_pp"].max()
    onehot_max = big["onehot_minus_base_pp"].max()
    real = (cf_vg_min > 10.0) and (plac_max < 5.0) and (onehot_max < 5.0)
    print(f"\n  cf VG lift (min over seeds): {cf_vg_min:+.1f}pp  (need >+10)")
    print(f"  placebo lift (max VG/NIG):   {plac_max:+.1f}pp  (need <+5)")
    print(f"  onehot lift (max VG/NIG):    {onehot_max:+.1f}pp  (need <+5)")
    print(f"\n  E1_VERIFY: {'CONFIRMED — genuine leakage-free smoothness transfer' if real else 'NOT CONFIRMED — investigate'}")
    print(f"Wrote ml_pathA_E1_verify.csv. Total time {time.time()-t0:.1f}s")
    return 0 if real else 2


if __name__ == "__main__":
    sys.exit(main())
