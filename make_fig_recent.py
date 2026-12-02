"""Figures for the most recent results (Sept 2026 rewrite).

fig_h1prime_ci.png        per-seed H1' LOFO means with 95% bootstrap CIs vs the bands
fig_meixner_probe.png     Meixner out-of-catalogue probe: overall + by cf_alg_order tertile
fig_dual_oracle_audit.png distribution of the oracle A vs oracle B disagreement on v5
fig_chf_decay.png         |phi(u)| decay for VG, CGMY, NIG and Meixner at one maturity
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cos_filters import CGMYParams, NIGParams, VGParams, cgmy_chf, nig_chf, vg_chf
from pathA_meixner_probe import MeixnerParams, meixner_chf

# 1. bootstrap CIs
ci = pd.read_csv("ml_pathA_h1prime_ci.csv")
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(ci))
ax.axhspan(70, 72, color="gold", alpha=0.25, label="tie band [70, 72)")
ax.axhline(72, color="green", ls="--", lw=1, label="confirm at 72.0")
ax.axhline(70, color="red", ls="--", lw=1, label="refute below 70.0")
ax.errorbar(x, ci["mean"], yerr=ci["half_width"], fmt="o", color="black",
            capsize=5, label="per-seed mean, 95% bootstrap CI")
ax.axhline(ci["mean"].mean(), color="black", lw=1, alpha=0.5,
           label=f"six-seed mean {ci['mean'].mean():.1f}%")
ax.set_xticks(x, [str(s) for s in ci["seed"]])
ax.set_xlabel("seed")
ax.set_ylabel("LOFO within-tolerance mean (%)")
ax.set_ylim(69, 73.5)
ax.set_title("H1': bootstrap intervals are much smaller than the seed spread")
ax.legend(fontsize=7, loc="upper left", ncol=2)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig_h1prime_ci.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 2. Meixner probe
mx = pd.read_csv("ml_pathA_meixner_probe.csv")
mx["third"] = pd.qcut(mx["cf_alg_order"], 3, labels=["slow decay", "middle", "fast decay"])
by = mx.groupby("third", observed=True)[["hit", "knn_hit", "sbf_hit"]].mean() * 100
overall = mx[["hit", "knn_hit", "sbf_hit"]].mean() * 100
names = ["H1' rule", "1-NN", "single-best-fixed"]
colors = ["tab:blue", "tab:orange", "gray"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=[0.8, 1.4])
a1.bar(names, overall.values, color=colors)
for i, v in enumerate(overall.values):
    a1.text(i, v + 1.5, f"{v:.1f}", ha="center", fontsize=9)
a1.axhspan(70, 72, color="gold", alpha=0.25, label="catalogue LOFO band")
a1.set_ylim(0, 100)
a1.set_ylabel("within tolerance at $10^{-6}$ (%)")
a1.set_title(f"Meixner, all {len(mx)} eligible puts")
a1.legend(fontsize=8, loc="upper right")
a1.grid(axis="y", alpha=0.3)
a1.tick_params(axis="x", labelsize=8)

w = 0.26
xx = np.arange(3)
for j, (col, nm, c) in enumerate(zip(["hit", "knn_hit", "sbf_hit"], names, colors)):
    a2.bar(xx + (j - 1) * w, by[col].values, w, label=nm, color=c)
a2.set_xticks(xx, [f"{t}\n(n={n})" for t, n in mx["third"].value_counts(sort=False).items()])
a2.set_ylim(0, 100)
a2.set_title("Split into thirds by cf_alg_order")
a2.legend(fontsize=8, loc="upper left")
a2.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("fig_meixner_probe.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 3. dual-oracle audit
d = pd.read_csv("dataset_pathA_v5_dual_oracle.csv",
                usecols=["model", "oracle_oracle_disagreement"])
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.logspace(-16, -5, 60)
for fam, c in zip(["VG", "CGMY", "NIG"], ["tab:red", "tab:blue", "tab:green"]):
    v = d.loc[d["model"] == fam, "oracle_oracle_disagreement"].clip(lower=1e-16)
    ax.hist(v, bins=bins, histtype="step", lw=1.5, color=c,
            label=f"{fam} (median {v.median():.0e})")
ax.axvline(1e-7, color="black", ls="--", lw=1, label="gate: tol/10 = $10^{-7}$")
ax.axvline(1e-6, color="black", ls=":", lw=1, label="label tolerance $10^{-6}$")
ax.set_xscale("log")
ax.set_xlabel("|oracle A (COS, N=16384) - oracle B (Carr-Madan)|")
ax.set_ylabel("number of instances")
ax.set_title(f"Two independent reference prices agree ({len(d):,} rows, v5)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("fig_dual_oracle_audit.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# 4. characteristic-function decay
u = np.logspace(0, 4, 400)
T, r = 0.5, 0.0
curves = {
    "VG ($\\sigma$=0.12, $\\nu$=0.2, $\\theta$=-0.14)": vg_chf(u, T, VGParams(0.12, 0.2, -0.14), r),
    "CGMY (Y=0.5)": cgmy_chf(u, T, CGMYParams(1.0, 5.0, 5.0, 0.5), r),
    "CGMY (Y=1.5)": cgmy_chf(u, T, CGMYParams(1.0, 5.0, 5.0, 1.5), r),
    "NIG ($\\alpha$=15, $\\beta$=-5, $\\delta$=0.5)": nig_chf(u, T, NIGParams(15.0, -5.0, 0.5), r),
    "Meixner ($\\alpha$=0.35, $\\beta$=0, $\\delta$=1.1)": meixner_chf(u, T, MeixnerParams(0.35, 0.0, 1.1), r),
}
fig, ax = plt.subplots(figsize=(7, 4))
for (lab, ph), ls in zip(curves.items(), ["-", "-", "--", "-", "-."]):
    ax.loglog(u, np.maximum(np.abs(ph), 1e-300), ls, lw=1.5, label=lab)
ax.axhline(1e-16, color="gray", lw=0.8)
ax.set_ylim(1e-18, 2)
ax.set_xlabel("frequency u")
ax.set_ylabel("$|\\varphi(u)|$")
ax.set_title(f"How fast the characteristic function decays (T = {T})")
ax.legend(fontsize=8, loc="lower left")
ax.grid(alpha=0.3, which="both", lw=0.3)
fig.tight_layout()
fig.savefig("fig_chf_decay.png", dpi=160, bbox_inches="tight")
plt.close(fig)

print("wrote fig_h1prime_ci.png fig_meixner_probe.png fig_dual_oracle_audit.png fig_chf_decay.png")
print("meixner overall", overall.round(1).to_dict())
print("meixner by third\n", by.round(1))
