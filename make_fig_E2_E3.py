"""Headline figures for the E2 repair and the E3 transfer asymmetry (judge fix F4).

fig_pathA_E2_verify.png: grouped bars, four configs x three LOFO folds, six-seed
mean with min-max whiskers, 75% H1 line and single-best-fixed line.
fig_pathA_E3_heatmap.png: six-seed mean within-tolerance, train->test matrix,
config 'drop'.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ver = pd.read_csv("ml_pathA_E2_verify.csv")
configs = ["base", "add", "drop", "replace"]
folds = ["VG", "CGMY", "NIG"]
labels = {"base": "Original", "add": "Original plus measured decay feature",
          "drop": "Both decay columns removed",
          "replace": "Both decay columns replaced by measured decay feature"}

fig, ax = plt.subplots(figsize=(8.5, 4.6))
width = 0.19
x = np.arange(len(folds))
for i, cfg in enumerate(configs):
    sub = ver[ver["config"] == cfg]
    means = [sub[f].mean() for f in folds]
    mins = [sub[f].min() for f in folds]
    maxs = [sub[f].max() for f in folds]
    err = [np.subtract(means, mins), np.subtract(maxs, means)]
    ax.bar(x + (i - 1.5) * width, means, width, yerr=err, capsize=3,
           label=labels[cfg])
ax.axhline(75, color="black", ls="--", lw=1, label="H1 threshold (75%)")
ax.axhline(57.0, color="gray", ls=":", lw=1.2, label="best single fixed filter (57.0%)")
ax.set_xticks(x, [f"{f} held out" for f in folds])
ax.set_ylabel("success rate (%), $\\varepsilon=10^{-6}$")
ax.set_title("Six-seed mean with one family held out, by feature set")
ax.set_ylim(0, 100)
ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig_pathA_E2_verify.png", dpi=160)
print("wrote fig_pathA_E2_verify.png")

e3 = pd.read_csv("ml_pathA_E3_probe.csv")
d = e3[e3["config"] == "drop"].groupby(["train_fam", "test_fam"])["within_tol"].mean()
fams = ["VG", "CGMY", "NIG"]
mat = np.full((3, 3), np.nan)
for i, a in enumerate(fams):
    for j, b in enumerate(fams):
        if a != b:
            mat[i, j] = d.loc[(a, b)]
fig2, ax2 = plt.subplots(figsize=(5.6, 4.6))
im = ax2.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100)
for i in range(3):
    for j in range(3):
        ax2.text(j, i, "-" if i == j else f"{mat[i, j]:.1f}%",
                 ha="center", va="center", fontsize=11)
ax2.set_xticks(range(3), [f"test {f}" for f in fams])
ax2.set_yticks(range(3), [f"train {f}" for f in fams])
ax2.set_title("E3: one-family transfer, config drop\n(six-seed mean within-tolerance)")
fig2.colorbar(im, shrink=0.8, label="%")
fig2.tight_layout()
fig2.savefig("fig_pathA_E3_heatmap.png", dpi=160)
print("wrote fig_pathA_E3_heatmap.png")
