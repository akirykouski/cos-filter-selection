"""H1' six-seed LOFO, identical to pathA_h1prime.py, but each per-filter forest is
fitted, used for its 90th-percentile prediction and freed before the next one
(memory-limited container). Same seeds, targets, settings and evaluation."""
import gc, sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from pathA_evaluate import eval_method
from pathA_h1prime import SEEDS, FEATS, QUANTILE, TOL, LABEL_F, LABEL_N

df = pd.read_csv("dataset_pathA_v5_dual_oracle.csv")
df = df[df[LABEL_N] > 0].reset_index(drop=True)
rows = []
for seed in SEEDS:
    fold = {}
    for ho in ("VG", "CGMY", "NIG"):
        tr = df[df["model"] != ho]; te = df[df["model"] == ho].reset_index(drop=True)
        Xtr, Xte = tr[FEATS].to_numpy(), te[FEATS].to_numpy()
        names, mats = [], []
        for col in tr.columns:
            if not col.endswith("_N") or col.startswith(("best", "oracle_")):
                continue
            yN = tr[col].to_numpy().astype(float); m = yN > 0
            if m.sum() < 100:
                continue
            reg = RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=seed)
            reg.fit(Xtr[m], np.log(yN[m]))
            tp = np.stack([t.predict(Xte).astype(np.float32) for t in reg.estimators_])
            names.append(col[:-2]); mats.append(np.exp(np.quantile(tp, QUANTILE, axis=0)))
            del reg, tp; gc.collect()
        mat = np.stack(mats); idx = np.argmin(mat, axis=0)
        yfp = np.array([names[i] for i in idx])
        yNp = np.clip(mat[idx, np.arange(len(te))].round().astype(int), 8, 4096)
        r = eval_method("H1prime", yfp, yNp, te[LABEL_F].to_numpy(), te[LABEL_N].to_numpy(),
                        te, te["ref_price"].to_numpy(), TOL)
        fold[ho] = r["within_tol_frac"] * 100
    mean = float(np.mean(list(fold.values())))
    print(f"{seed:>9} {fold['VG']:6.2f} {fold['CGMY']:6.2f} {fold['NIG']:6.2f} {mean:6.2f}", flush=True)
    rows.append({"seed": seed, **fold, "mean": mean})
    pd.DataFrame(rows).to_csv("ml_pathA_h1prime_linux.csv", index=False)
