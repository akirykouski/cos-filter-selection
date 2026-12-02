"""Six-seed dispersion for the single-seed headline configurations (judge fix F8).

Re-runs, over the six repo-standard seeds, the two configurations whose thesis
headline numbers were single-seed (20260513):
  (a) random 75/25 split, committed feature set, unified N: RF and 1-NN
      within-tolerance (thesis 4.2: 89.6 / 62.8).
  (b) LOFO with family-invariant features + per-filter-N regressors, RF
      (thesis 4.4 diagnostic: 74.8 / 87.8 / 2.4).
LOFO-base dispersion already exists in ml_pathA_E2_verify.csv (config base).

Dataset: dataset_pathA_v2_qmc_E1.csv (the executed Path-A protocol), tol 1e-6.
Output: ml_pathA_seed_dispersion.csv. Exit 0 on completion.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier

from pathA_evaluate import (
    prepare, eval_method, fit_per_filter_N, predict_per_filter_N,
)

TOL = 1e-6
SEEDS = [20260513, 7, 101, 2027, 31337, 99]
LABEL_F, LABEL_N = "best_filter_tol6", "best_N_tol6"


def rf_and_knn_random_split(dfp, feats, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(dfp))
    cut = int(0.75 * len(dfp))
    tr, te = dfp.iloc[idx[:cut]], dfp.iloc[idx[cut:]].reset_index(drop=True)
    Xtr, Xte = tr[feats].to_numpy(), te[feats].to_numpy()
    yf_tr, yf_te = tr[LABEL_F].to_numpy(), te[LABEL_F].to_numpy()
    yN_tr, yN_te = tr[LABEL_N].to_numpy(), te[LABEL_N].to_numpy()
    ref = te["ref_price"].to_numpy()
    counts = pd.Series(yf_tr).value_counts()
    rare = counts[counts < 5].index.tolist()
    if rare:
        yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed).fit(Xtr, yf_tr)
    reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed).fit(
        Xtr, np.log(yN_tr.astype(float)))
    yNp = np.clip(np.exp(reg.predict(Xte)).round().astype(int), 8, 4096)
    rf = eval_method("RF", clf.predict(Xte), yNp, yf_te, yN_te, te, ref, TOL)
    knn = KNeighborsClassifier(n_neighbors=1, n_jobs=-1).fit(Xtr, yf_tr)
    nn = eval_method("1NN", knn.predict(Xte),
                     np.full(len(te), int(np.median(yN_tr))), yf_te, yN_te, te, ref, TOL)
    return rf["within_tol_frac"] * 100, nn["within_tol_frac"] * 100


def diag_lofo(dfp, feats, seed):
    out = {}
    for ho in ("VG", "CGMY", "NIG"):
        tr = dfp[dfp["model"] != ho]
        te = dfp[dfp["model"] == ho].reset_index(drop=True)
        Xtr, Xte = tr[feats].to_numpy(), te[feats].to_numpy()
        yf_tr, yf_te = tr[LABEL_F].to_numpy(), te[LABEL_F].to_numpy()
        yN_tr, yN_te = tr[LABEL_N].to_numpy(), te[LABEL_N].to_numpy()
        counts = pd.Series(yf_tr).value_counts()
        rare = counts[counts < 5].index.tolist()
        if rare:
            yf_tr = np.where(np.isin(yf_tr, rare), "none", yf_tr)
        clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=seed).fit(Xtr, yf_tr)
        yfp = clf.predict(Xte)
        global_reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=seed).fit(
            Xtr, np.log(yN_tr.astype(float)))
        per = fit_per_filter_N(Xtr, yf_tr, yN_tr, seed)
        yNp = predict_per_filter_N(per, Xte, yfp, global_reg)
        r = eval_method("RFdiag", yfp, yNp, yf_te, yN_te, te,
                        te["ref_price"].to_numpy(), TOL)
        out[ho] = r["within_tol_frac"] * 100
    return out


def main():
    t0 = time.time()
    df = pd.read_csv("dataset_pathA_v2_qmc_E1.csv")
    dfp, feats_full = prepare(df, LABEL_F, LABEL_N, family_invariant=False)
    dfp_inv, feats_inv = prepare(df, LABEL_F, LABEL_N, family_invariant=True)
    rows = []
    for seed in SEEDS:
        rf, nn = rf_and_knn_random_split(dfp, feats_full, seed)
        diag = diag_lofo(dfp_inv, feats_inv, seed)
        diag_mean = float(np.mean(list(diag.values())))
        print(f"seed {seed}: random-split RF {rf:.1f}% 1NN {nn:.1f}% | "
              f"diag LOFO CGMY {diag['CGMY']:.1f}% NIG {diag['NIG']:.1f}% "
              f"VG {diag['VG']:.1f}% mean {diag_mean:.1f}%", flush=True)
        rows.append({"seed": seed, "rs_RF": rf, "rs_1NN": nn,
                     "diag_CGMY": diag["CGMY"], "diag_NIG": diag["NIG"],
                     "diag_VG": diag["VG"], "diag_mean": diag_mean})
    out = pd.DataFrame(rows)
    out.to_csv("ml_pathA_seed_dispersion.csv", index=False)
    s = out.describe().loc[["mean", "min", "max"]]
    print("\n" + s.to_string(float_format=lambda v: f"{v:.1f}"))
    print(f"\nDone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
