"""Figures for the second supervisor review.

  fig_review2_margin_<set>.png  success rate against the margin m for the main
                                rule R(C2, T*, m): calibration subsets of the
                                training families and the held-out family.
  fig_review2_cost_<set>.png    share of options outside the tolerance against
                                the time per option, single option and batch.

<set> is v5 (exploratory) or final (fresh set F).
Run: .venv/bin/python make_fig_review2.py v5|final
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"fixed none": "#2a78d6", "fixed exp_p6": "#eb6834", "adaptive": "#1baf7a",
     "learned C2": "#eda100", "learned other": "#e87ba4"}
FAMS = ("VG", "CGMY", "NIG")
MARGINS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0)


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_margin(which, T):
    path = "ml_review2_margin_curve.csv" if which == "v5" else "ml_review2_final_margin_curve.csv"
    mc = pd.read_csv(os.path.join(BASE, path))
    mc = mc[(mc["catalogue"] == "C2") & (mc["trees"] == T)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, ho in zip(axes, FAMS):
        g = mc[mc["held_out"] == ho].groupby(["scheme", "m"])[["cal_success", "heldout_success"]].mean()
        for scheme, col, lw, mk, ms in (("CAL-F", "#6250d6", 4.0, "o", 7), ("CAL-R", "#1baf7a", 1.6, "s", 4)):
            s = g.loc[scheme]
            ax.plot(s.index, s["cal_success"], ls="--", color=col, lw=1.4, marker=mk, ms=4,
                    label=f"{scheme}: calibration subset (training families)")
            ax.plot(s.index, s["heldout_success"], ls="-", color=col, lw=lw, marker=mk, ms=ms,
                    alpha=0.55 if scheme == "CAL-F" else 1.0, label=f"{scheme}: held-out family")
        ax.axhline(99.5, color=INK2, lw=1, ls=":")
        ax.text(16, 99.3, "99.5% target", ha="right", va="top", fontsize=7, color=INK2)
        low = g.loc["CAL-F"]["cal_success"]
        low = low[low < 80]
        if len(low):
            txt = ", ".join(f"{v:.1f}%" for v in low.values)
            ms_ = " and ".join(f"{m:g}" for m in low.index)
            ax.text(1.7, 80.6, f"CAL-F calibration at m = {ms_}\nis below the axis ({txt})",
                    fontsize=6.5, color=INK2, va="bottom")
        ax.set_xscale("log")
        major = [m for m in MARGINS if m != 1.25]
        ax.set_xticks(major)
        ax.set_xticklabels([f"{m:g}" for m in major], fontsize=7)
        ax.set_xticks([1.25], minor=True)
        ax.set_xticklabels([""], minor=True)
        ax.set_ylim(80, 100.4)
        ax.set_title(f"held-out {ho}", fontsize=9, color=INK)
        ax.set_xlabel("margin m", fontsize=8, color=INK2)
        style(ax)
    axes[0].set_ylabel("within tolerance (%)", fontsize=8, color=INK2)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    tag = "exploratory, v5" if which == "v5" else "final assessment, fresh set F"
    fig.suptitle(f"Rule R(C2, T={T}, m): success against the margin, six-seed mean ({tag})",
                 fontsize=10, color=INK)
    fig.tight_layout()
    out = os.path.join(BASE, f"fig_review2_margin_{which}.png")
    fig.savefig(out, dpi=160)
    print("wrote", out)


def fig_cost(which, T):
    import review2_eval as E
    costs = E.Costs()
    summ = pd.read_csv(os.path.join(BASE, "ml_review2_cost_v5_summary.csv" if which == "v5"
                                    else "ml_review2_cost_final_summary.csv"))
    curve = pd.read_csv(os.path.join(BASE, "ml_review2_fixed_curve.csv" if which == "v5"
                                     else "ml_review2_final_fixed_curve.csv"))
    scope = "six-seed mean" if which == "v5" else "headline"
    pooled = summ[(summ["held_out"] == "pooled") & (summ["scope"] == scope)].set_index("method")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    for ax, mode in zip(axes, ("single", "batch")):
        for f in ("none", "exp_p6"):
            cv = curve[curve["filter"] == f].groupby("N")["heldout_success"].mean()
            t = [np.mean([costs.cos_us(mode, fam, f, N) for fam in FAMS]) for N in cv.index]
            fail = np.maximum(100 - cv.values, 0.005)
            ax.plot(t, fail, color=C[f"fixed {f}"], lw=1.8, marker="o", ms=3, label=f"fixed N, {f}")
            for N, x, y in zip(cv.index, t, fail):
                if N in (128, 1024, 4096) and f == "none":
                    # N=4096 sits on the zero-failure floor: label it below the point so it
                    # does not cover the adaptive markers drawn on the same floor
                    ax.annotate(f"N={N}", (x, y), textcoords="offset points",
                                xytext=(0, -11) if N == 4096 else (-4, -11), fontsize=6, color=INK2,
                                ha="center" if N == 4096 else "right")
        # adaptive COS, term-reuse implementation only (the independent-call
        # variants have the same accuracy and are slower; they are in the tables)
        for name, mk, filled, lab in (
                ("adaptive doubling none, delta=1e-06 [reuse]", "^", True, "adaptive, no filter, δ = 1e-6"),
                ("adaptive doubling none, delta=1e-07 [reuse]", "s", True, "adaptive, no filter, δ = 1e-7"),
                ("adaptive doubling exp_p6, delta=1e-06 [reuse]", "^", False, "adaptive, exp_p6, δ = 1e-6"),
                ("adaptive doubling exp_p6, delta=1e-07 [reuse]", "s", False, "adaptive, exp_p6, δ = 1e-7")):
            r = pooled.loc[name]
            ax.scatter(r[f"{mode}_us"], max(100 - r["success"], 0.005), marker=mk, s=50, zorder=5, lw=1.2,
                       color=C["adaptive"] if filled else "white", edgecolor=INK if filled else C["adaptive"],
                       label=f"{lab} (term reuse)")
        lc = [f"learned C2 T={t_} CAL-F" for t_ in (25, 50, 100, 200)]
        lc = [m for m in lc if m in pooled.index]
        xs = [pooled.loc[m, f"{mode}_us"] for m in lc]
        ys = [max(100 - pooled.loc[m, "success"], 0.005) for m in lc]
        ax.plot(xs, ys, color=C["learned C2"], lw=1.5, marker="D", ms=6, mec=INK, mew=0.5,
                label="learned C2, CAL-F, T = 25, 50, 100, 200 along the line")
        for k, (m, x, y) in enumerate(zip(lc, xs, ys)):
            if k in (1, 2):
                continue          # 50 and 100 trees lie on the line between 25 and 200; labels would collide
            ax.annotate(m.split()[2], (x, y), textcoords="offset points",
                        xytext=(5, -11) if mode == "batch" else (5, -10 if k % 2 == 0 else 6),
                        fontsize=6, color=INK2)
        for m, mk in ((f"learned C2 T={T} CAL-R", "P"), (f"learned C9 T={T} CAL-F", "X"),
                      (f"learned CH T={T} CAL-F", "*")):
            if m in pooled.index:
                ax.scatter(pooled.loc[m, f"{mode}_us"], max(100 - pooled.loc[m, "success"], 0.005),
                           marker=mk, s=55, color=C["learned other"], edgecolor=INK, lw=0.5, zorder=6,
                           label=m.replace("learned ", "learned ").replace(f" T={T}", f", T={T},"))
        ax.axhline(0.5, color=INK2, lw=1, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(bottom=0.0018)
        ax.set_xlabel("mean time per option (µs, single thread)", fontsize=8, color=INK2)
        ax.set_title("one option at a time" if mode == "single" else "batch (vectorised)",
                     fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("outside tolerance (%, log scale)", fontsize=8, color=INK2)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    tag = "exploratory, v5 LOFO, six-seed mean" if which == "v5" else \
        "final assessment, fresh set F, headline seed"
    fig.suptitle(f"Reliability against cost, pooled over the three held-out families ({tag}).\n"
                 f"Dotted line: 0.5% outside tolerance (99.5% within). Zero failures are drawn at 0.005%.",
                 fontsize=9, color=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = os.path.join(BASE, f"fig_review2_cost_{which}.png")
    fig.savefig(out, dpi=160)
    print("wrote", out)


if __name__ == "__main__":
    which = sys.argv[1]
    T = json.load(open(os.path.join(BASE, "review2_frozen_config.json")))["trees"] \
        if os.path.exists(os.path.join(BASE, "review2_frozen_config.json")) else 25
    fig_margin(which, T)
    fig_cost(which, T)
