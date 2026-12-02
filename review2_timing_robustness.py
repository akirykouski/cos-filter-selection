"""A second timing run (run B, or run C) as a robustness check of the cost comparison.

The reported cost tables use timing run A (ml_review2_timing.csv). Run B is a
second run of `review2_costs.py timing`, taken later in the night under a
different load (ml_review2_timing_runB.csv, with its own load columns). This
script re-scores the frozen final assessment with the run-B component times
and compares the two runs. It reads the committed per-option results and
writes only new files; the reported tables are not touched.

Writes:
  ml_review2_cost_final_summary_runB.csv   cost summary with run-B times
  ml_review2_comparability_runB.csv        comparability statement with run-B times
  ml_review2_timing_robustness.csv         run A against run B, pooled, headline seed

Run: .venv/bin/python review2_timing_robustness.py   (about 1 minute)
     .venv/bin/python review2_timing_robustness.py runC   (another run, same outputs with suffix _runC)
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import review2 as R
import review2_eval as E

B = E.BASE
TAG = sys.argv[1] if len(sys.argv) > 1 else "runB"
RUN_B = os.path.join(B, f"ml_review2_timing_{TAG}.csv")
L = TAG[3:] if TAG.startswith("run") else TAG     # column suffix and label: B, C, ...
assert os.path.exists(RUN_B), "run B timing file missing"

_orig_init = E.Costs.__init__


def _init_run_b(self, path=RUN_B):
    _orig_init(self, path)


E.Costs.__init__ = _init_run_b          # every Costs() below reads run B

cfg = E.check_frozen()
data = E.load_combined()
tab = E.cost_table(os.path.join(B, "ml_review2_final.csv"), os.path.join(B, "ml_review2_final_choices.csv"),
                   os.path.join(B, "ml_review2_final_baselines.csv"), data, data.is_f,
                   os.path.join(B, f"ml_review2_cost_final_{TAG}.csv"), f"F final, timing run {L}")
res_b = E.summarise(tab, data, data.is_f, lambda sd, ho: os.path.join(R.CACHE, f"final_{sd}_{ho}.npz"),
                    os.path.join(B, f"ml_review2_cost_final_summary_{TAG}.csv"))
main = f"learned C2 T={cfg['trees']} CAL-F"
comp_b = E.comparability(res_b, main)
comp_b.to_csv(os.path.join(B, f"ml_review2_comparability_{TAG}.csv"), index=False)

res_a = pd.read_csv(os.path.join(B, "ml_review2_cost_final_summary.csv"))
comp_a = pd.read_csv(os.path.join(B, "ml_review2_comparability.csv"))

key = ["method", "held_out", "scope"]
m = res_a[key + ["success", "single_us", "batch_us"]].merge(
    res_b[key + ["success", "single_us", "batch_us"]], on=key, suffixes=("_A", f"_{L}"))
assert np.allclose(m["success_A"], m[f"success_{L}"]), "accuracy must not depend on the timing run"
m[f"single_ratio_{L}_over_A"] = m[f"single_us_{L}"] / m["single_us_A"]
m[f"batch_ratio_{L}_over_A"] = m[f"batch_us_{L}"] / m["batch_us_A"]
pooled = m[(m["held_out"] == "pooled") & (m["scope"] == "headline")].copy()

ck = ["scope", "held_out", "mode", "baseline"]
v = comp_a[ck + ["reduces_cost_at_comparable_reliability"]].merge(
    comp_b[ck + ["reduces_cost_at_comparable_reliability"]], on=ck, suffixes=("_A", f"_{L}"))
changed = v[v["reduces_cost_at_comparable_reliability_A"] != v[f"reduces_cost_at_comparable_reliability_{L}"]]

ta, tb = pd.read_csv(os.path.join(B, "ml_review2_timing.csv")), pd.read_csv(RUN_B)
summary = {
    "load_start_A": float(ta["load_start"].iloc[0]) if "load_start" in ta else np.nan,
    "load_end_A": float(ta["load_end"].iloc[0]) if "load_end" in ta else np.nan,
    f"load_start_{L}": float(tb["load_start"].iloc[0]) if "load_start" in tb else np.nan,
    f"load_end_{L}": float(tb["load_end"].iloc[0]) if "load_end" in tb else np.nan,
    "spearman_single_order": float(spearmanr(pooled["single_us_A"], pooled[f"single_us_{L}"])[0]),
    "spearman_batch_order": float(spearmanr(pooled["batch_us_A"], pooled[f"batch_us_{L}"])[0]),
    "median_single_ratio": float(pooled[f"single_ratio_{L}_over_A"].median()),
    "median_batch_ratio": float(pooled[f"batch_ratio_{L}_over_A"].median()),
    "comparability_rows": int(len(v)),
    "comparability_verdicts_changed": int(len(changed)),
    "main_reduces_cost_vs_any_baseline_A_pooled_headline": bool(
        comp_a.query("held_out == 'pooled' and scope == 'headline'")["reduces_cost_at_comparable_reliability"].any()),
    f"main_reduces_cost_vs_any_baseline_{L}_pooled_headline": bool(
        comp_b.query("held_out == 'pooled' and scope == 'headline'")["reduces_cost_at_comparable_reliability"].any()),
}
pooled.to_csv(os.path.join(B, "ml_review2_timing_robustness.csv" if TAG == "runB" else f"ml_review2_timing_robustness_{TAG}.csv"), index=False)
pd.DataFrame([summary]).to_csv(os.path.join(B, "ml_review2_timing_robustness_summary.csv" if TAG == "runB" else f"ml_review2_timing_robustness_summary_{TAG}.csv"), index=False)

show = ["learned C2 T=25 CAL-F", "fixed none, N calibrated on training families",
        "fixed exp_p6, N calibrated on training families",
        "adaptive doubling none, delta=1e-06 [reuse]", "adaptive doubling none, delta=1e-07 [reuse]",
        "adaptive doubling none, delta=1e-06 [independent]", "adaptive doubling exp_p6, delta=1e-06 [reuse]"]
with pd.option_context("display.width", 200):
    print(pooled.set_index("method").loc[show, ["single_us_A", f"single_us_{L}", "batch_us_A", f"batch_us_{L}"]]
          .round(1).to_string())
print(pd.Series(summary).to_string())
if len(changed):
    print("verdicts that change between the runs:")
    print(changed.to_string(index=False))
