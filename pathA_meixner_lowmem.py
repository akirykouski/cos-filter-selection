"""Meixner probe scoring (H1' rule fitted on all of v5, seed FIT_SEED), one forest at a time."""
import gc
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
import pathA_meixner_probe as M
from pathA_h1prime import FEATS, QUANTILE, TOL, LABEL_N

cat = pd.read_csv("dataset_pathA_v5_dual_oracle.csv")
cat = cat[cat[LABEL_N] > 0].reset_index(drop=True)
mx = pd.read_csv("ml_pathA_meixner_probe.csv")
Xtr, Xte = cat[FEATS].to_numpy(), mx[FEATS].to_numpy()
names, mats = [], []
for col in cat.columns:
    if not col.endswith("_N") or col.startswith(("best", "oracle_")):
        continue
    yN = cat[col].to_numpy().astype(float); m = yN > 0
    if m.sum() < 100:
        continue
    reg = RandomForestRegressor(n_estimators=200, n_jobs=2, random_state=M.FIT_SEED)
    reg.fit(Xtr[m], np.log(yN[m]))
    tp = np.stack([t.predict(Xte).astype(np.float32) for t in reg.estimators_])
    names.append(col[:-2]); mats.append(np.exp(np.quantile(tp, QUANTILE, axis=0)))
    del reg, tp; gc.collect()
mat = np.stack(mats); idx = np.argmin(mat, axis=0)
yfp = [names[i] for i in idx]
yNp = np.clip(mat[idx, np.arange(len(mx))].round().astype(int), 8, 4096)
err = np.array([abs(M.price_at(mx.iloc[i], yfp[i], yNp[i]) - mx["ref_fourier_price"].iloc[i]) for i in range(len(mx))])
print(f"MEIXNER {100 * (err < TOL).mean():.2f}% within tolerance on {len(mx)} puts")
