"""Confirmatory E2-style verification on the dual-oracle-relabelled dataset (v3).

Same protocol as pathA_E2_verify.py — RF, unified-N, 3 LOFO folds, the same six
seeds, configs base/add/drop/replace — but run on dataset_pathA_v3_dual_oracle.csv,
whose reference prices come from the independent adaptive-Fourier oracle and whose
rows passed the dual-oracle eligibility gate (13,852 of 14,782).

Gates (declared before this script was first run, mirroring pathA_E2_verify.py):
  (R) VG recovery, both drop and replace: mean > 70 and min > 60
  (H) H1 bar, both drop and replace: LOFO mean >= 75 and min >= 73
  (M) margin: LOFO mean of drop and replace each >= 10pp over the v3 single-best-fixed
      LOFO mean computed in this same run.

Usage: .venv/bin/python -u pathA_v3_verify.py
Writes ml_pathA_v3_verify.csv (per seed/config/fold) and ml_pathA_v3_sbf.csv, exits
0 on completion (gate verdicts are printed, not exit-coded, matching E2 verify).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from pathA_evaluate import prepare, eval_method, make_chf_cum
from pathA_E2_verify import rf_within_tol, TOL, SEEDS, LABEL_F, LABEL_N, DROP
from cos_filters import cos_put_price

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "dataset_pathA_v3_dual_oracle.csv")


def single_best_fixed(df_tr, df_te):
    yf = pd.Series(df_tr[LABEL_F]).value_counts().idxmax()
    yN = int(np.median(df_tr[LABEL_N]))
    within = 0
    for _, row in df_te.iterrows():
        chf, cum = make_chf_cum(row)
        try:
            p = cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]), K=float(row["K"]),
                              T=float(row["T"]), r=float(row["r"]), N=yN, L=10.0, filter_name=yf)
            if abs(p - row["ref_price"]) < TOL:
                within += 1
        except Exception:
            pass
    return within / len(df_te) * 100


def main():
    t0 = time.time()
    df = pd.read_csv(CSV)
    assert "cf_alg_order" in df.columns
    dfp, base_feats = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    base_feats = list(base_feats)
    for d in DROP:
        assert d in base_feats, f"{d} not in base_feats — drop ablation would be a no-op"
    kept = [f for f in base_feats if f not in DROP]
    configs = {
        "base": base_feats,
        "add": base_feats + ["cf_alg_order"],
        "drop": kept,
        "replace": kept + ["cf_alg_order"],
    }
    print(f"Loaded {len(dfp)} rows (v3, dual-oracle reference). "
          f"{len(SEEDS)} seeds x {len(configs)} configs x 3 folds.")

    sbf = {}
    for ho in ("VG", "CGMY", "NIG"):
        tr = dfp[dfp["model"] != ho]; te = dfp[dfp["model"] == ho]
        sbf[ho] = single_best_fixed(tr, te)
    sbf_mean = float(np.mean(list(sbf.values())))
    pd.DataFrame([{**sbf, "mean": sbf_mean}]).to_csv(os.path.join(BASE, "ml_pathA_v3_sbf.csv"), index=False)
    print(f"single-best-fixed LOFO (v3): VG {sbf['VG']:.1f}% CGMY {sbf['CGMY']:.1f}% "
          f"NIG {sbf['NIG']:.1f}% mean {sbf_mean:.1f}%\n")

    rows = []
    print(f"{'seed':>9} {'config':>8} {'VG':>7} {'CGMY':>7} {'NIG':>7} {'mean':>7}", flush=True)
    for seed in SEEDS:
        for name, feats in configs.items():
            fold = {}
            for ho in ("VG", "CGMY", "NIG"):
                tr = dfp[dfp["model"] != ho]; te = dfp[dfp["model"] == ho]
                fold[ho] = rf_within_tol(tr, te, feats, seed) * 100
            mean = float(np.mean(list(fold.values())))
            print(f"{seed:>9} {name:>8} {fold['VG']:>6.1f}% {fold['CGMY']:>6.1f}% "
                  f"{fold['NIG']:>6.1f}% {mean:>6.1f}%", flush=True)
            rows.append({"seed": seed, "config": name, "VG": fold["VG"], "CGMY": fold["CGMY"],
                         "NIG": fold["NIG"], "mean": mean})

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "ml_pathA_v3_verify.csv"), index=False)

    print("\n" + "=" * 72)
    verdicts = []
    for name in ("drop", "replace"):
        sub = out[out["config"] == name]
        r_ok = sub["VG"].mean() > 70 and sub["VG"].min() > 60
        h_ok = sub["mean"].mean() >= 75 and sub["mean"].min() >= 73
        m_ok = sub["mean"].mean() - sbf_mean >= 10
        verdicts += [r_ok, h_ok, m_ok]
        print(f"{name:>8}: VG {sub['VG'].mean():.1f} (min {sub['VG'].min():.1f}) R={'PASS' if r_ok else 'FAIL'} | "
              f"mean {sub['mean'].mean():.1f} (min {sub['mean'].min():.1f}) H={'PASS' if h_ok else 'FAIL'} | "
              f"margin +{sub['mean'].mean() - sbf_mean:.1f}pp M={'PASS' if m_ok else 'FAIL'}")
    print(f"\nV3_VERIFY: {'CONFIRMED' if all(verdicts) else 'NOT CONFIRMED'} "
          f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
