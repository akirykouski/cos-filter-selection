"""Exact ties between the predicted N of the two filters (none, exp_p6) for the
final rule on the fresh set F, headline seed, and the success rate when the
ties go to the other filter. Writes ml_review2_ties.csv.

Run: .venv/bin/python review2_ties.py   (about 2 minutes)
"""
import numpy as np
import pandas as pd

import review2 as R
import review2_eval as E

SEED, T, CAT = 20260513, 25, ["none", "exp_p6"]
data = E.load_combined()
out = []
for ho in R.FAMS:
    tr = np.flatnonzero(~data.is_f & (data.model != ho))
    te = np.flatnonzero(data.is_f & (data.model == ho))
    A, B = [f for f in R.FAMS if f != ho]
    rA, rB = tr[data.model[tr] == A], tr[data.model[tr] == B]
    pa = R.fit_predict(data, rA, {"cal": rB}, SEED, CAT)
    pb = R.fit_predict(data, rB, {"cal": rA}, SEED, CAT)
    fa, na = R.decide(pa, CAT, "cal", T)
    fb, nb = R.decide(pb, CAT, "cal", T)
    m, _, _ = R.calibrate(data, np.concatenate([rB, rA]), np.concatenate([fa, fb]), np.concatenate([na, nb]))
    pd_ = R.fit_predict(data, tr, {"H": te}, SEED, CAT)
    n0, n6 = pd_["none"]["H"][T], pd_["exp_p6"]["H"][T]
    j = R.ceil_grid_index(m * np.minimum(n0, n6))
    f_none = np.where(n0 <= n6, "none", "exp_p6")
    f_p6 = np.where(n6 <= n0, "exp_p6", "none")
    out.append({"held_out": ho, "margin": m, "rows": len(te), "ties": int((n0 == n6).sum()),
                "success_ties_to_none": float(R.success(data, te, f_none, j).mean() * 100),
                "success_ties_to_exp_p6": float(R.success(data, te, f_p6, j).mean() * 100)})
    print(out[-1], flush=True)
pd.DataFrame(out).to_csv("ml_review2_ties.csv", index=False)
