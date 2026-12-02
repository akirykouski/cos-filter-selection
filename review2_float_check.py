"""Sensitivity of the final rule to the floating-point convention of the
per-tree predictions (fresh set F, headline seed, C2, 25 trees, CAL-F).

The frozen rule keeps the per-tree predictions of log N in float32
(review2.per_tree_quantiles). With float32, a prediction that equals a grid
value maps back to exactly that grid N. In float64, exp(log N) can exceed N by
one unit in the last place, and rounding up to the grid then moves it one step
higher. This script runs the same rule both ways. Writes
ml_review2_float_check.csv.

Run: .venv/bin/python review2_float_check.py   (about 2 minutes)
"""
import numpy as np
import pandas as pd

import review2 as R
import review2_eval as E

SEED, T, CAT = 20260513, 25, ["none", "exp_p6"]
data = E.load_combined()


def quantiles(reg, X, dtype):
    tp = np.stack([t.predict(X).astype(dtype) for t in reg.estimators_[:T]])
    return np.exp(np.quantile(tp, R.Q, axis=0))


def run(fit_rows, eval_rows, dtype):
    out = {}
    Xf = data.X(fit_rows)
    for f in CAT:
        y = data.first_lab[fit_rows, data.fidx[f]]
        m = y > 0
        reg = R.fit_forest(Xf[m], np.log(y[m].astype(float)), SEED)
        out[f] = quantiles(reg, data.X(eval_rows), dtype)
    mat = np.stack([out[f] for f in CAT])
    k = np.argmin(mat, axis=0)
    return np.array(CAT)[k], mat[k, np.arange(mat.shape[1])]


rows = []
for ho in R.FAMS:
    tr = np.flatnonzero(~data.is_f & (data.model != ho))
    te = np.flatnonzero(data.is_f & (data.model == ho))
    A, B = [f for f in R.FAMS if f != ho]
    rA, rB = tr[data.model[tr] == A], tr[data.model[tr] == B]
    for name, dtype in (("float32", np.float32), ("float64", np.float64)):
        fa, na = run(rA, rB, dtype)
        fb, nb = run(rB, rA, dtype)
        m, _, curve = R.calibrate(data, np.concatenate([rB, rA]), np.concatenate([fa, fb]), np.concatenate([na, nb]))
        fh, nh = run(tr, te, dtype)
        j = R.ceil_grid_index(m * nh)
        hit = R.success(data, te, fh, j)
        rows.append({"held_out": ho, "precision": name, "margin": m, "cal_success_m3": curve[3.0] * 100,
                     "heldout_success": hit.mean() * 100, "n_fail": int((~hit).sum()),
                     "mean_N": float(R.G[j].mean())})
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("ml_review2_float_check.csv", index=False)
