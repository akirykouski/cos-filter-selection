#!/usr/bin/env python3
"""
verify_numbers.py — deterministic re-derivation of every headline number cited in
the thesis briefs (MEETING_2026_05_11.md, MEETING_2026_06_20.md) and
deep_research_draft.md, straight from the raw result CSVs.

Each check compares a CLAIMED value (as written in the prose) against the value
recomputed here from disk. Exit 0 iff all numeric claims match within tolerance.

Run: .venv/bin/python verify_numbers.py
"""
import sys
import pandas as pd

FAILS = []
CHECKS = 0

def chk(label, claimed, actual, tol=0.6, unit="pp"):
    """Compare claimed vs actual. tol is absolute, in the same unit as the values."""
    global CHECKS
    CHECKS += 1
    ok = abs(claimed - actual) <= tol
    flag = "OK " if ok else "FAIL"
    if not ok:
        FAILS.append(label)
    print(f"  [{flag}] {label:52s} claimed={claimed:>9.4g}  actual={actual:>9.4g}  ({unit}, tol={tol})")
    return ok

def geq(label, floor, actual, tol=0.05, unit="pp"):
    """One-sided: actual must be >= floor (tiny tol absorbs float noise). For
    'every seed >= X' style claims, pass the per-seed minimum as `actual`."""
    global CHECKS
    CHECKS += 1
    ok = actual >= floor - tol
    flag = "OK " if ok else "FAIL"
    if not ok:
        FAILS.append(label)
    print(f"  [{flag}] {label:52s} floor>={floor:>8.4g}  actual={actual:>9.4g}  ({unit})")
    return ok

def pct(x):
    return 100.0 * x

def row(df, method):
    return df[df["method"] == method].iloc[0]

def lofo_mean(r):
    return (r["LOFO_CGMY"] + r["LOFO_NIG"] + r["LOFO_VG"]) / 3.0

print("=" * 90)
print("BLOCK A — May-11 brief: uniform dataset (ml_tol6_results.csv), eps=1e-6")
print("=" * 90)
u = pd.read_csv("ml_tol6_results.csv")
rf = row(u, "RF 1-step")
chk("uniform RF within-tol = 82.9%", 82.9, pct(rf["within_tol_frac"]))
chk("uniform RF mean N = 124", 124, rf["mean_N"], tol=1.5, unit="N")
jk = row(u, "Junike (analytic L,N)")
chk("uniform Junike within-tol = 97.3%", 97.3, pct(jk["within_tol_frac"]))
chk("uniform Junike mean N = 1347", 1347, jk["mean_N"], tol=2, unit="N")
bl = row(u, "Baseline (none + median N)")
chk("uniform baseline within-tol = 52.4%", 52.4, pct(bl["within_tol_frac"]))
orc = row(u, "Oracle")
chk("uniform oracle within-tol = 99.5%", 99.5, pct(orc["within_tol_frac"]))
chk("uniform oracle mean N = 140", 140, orc["mean_N"], tol=1.5, unit="N")

print("=" * 90)
print("BLOCK B — May-11 brief: hard-regime dataset (ml_hard_tol6_results.csv), eps=1e-6")
print("=" * 90)
h = pd.read_csv("ml_hard_tol6_results.csv")
chk("hard RF within-tol = 63.9%", 63.9, pct(row(h, "RF 1-step")["within_tol_frac"]))
chk("hard RF mean N = 258", 258, row(h, "RF 1-step")["mean_N"], tol=1.5, unit="N")
chk("hard Junike within-tol = 82.6%", 82.6, pct(row(h, "Junike (analytic L,N)")["within_tol_frac"]))
chk("hard Junike mean N = 2924", 2924, row(h, "Junike (analytic L,N)")["mean_N"], tol=2, unit="N")
chk("hard baseline within-tol = 32.3%", 32.3, pct(row(h, "Baseline (none + median N)")["within_tol_frac"]))
chk("hard NN within-tol = 64.5%", 64.5, pct(row(h, "NN 1-step")["within_tol_frac"]))

print("=" * 90)
print("BLOCK C — Jun-20 brief: Path A LOFO unified-N (ml_pathA_qmc_tol6_headline.csv)")
print("=" * 90)
q = pd.read_csv("ml_pathA_qmc_tol6_headline.csv")
rfq = row(q, "RF 1-step")
chk("LOFO RF CGMY = 68.8%", 68.8, pct(rfq["LOFO_CGMY"]))
chk("LOFO RF NIG  = 74.0%", 74.0, pct(rfq["LOFO_NIG"]))
chk("LOFO RF VG   = 16.1%", 16.1, pct(rfq["LOFO_VG"]))
chk("LOFO RF mean = 53.0%", 53.0, pct(lofo_mean(rfq)))
sbf = row(q, "single-best-fixed (none)")
chk("baseline single-best-fixed CGMY = 70.3%", 70.3, pct(sbf["LOFO_CGMY"]))
chk("baseline single-best-fixed NIG  = 81.2%", 81.2, pct(sbf["LOFO_NIG"]))
chk("baseline single-best-fixed VG   = 19.6%", 19.6, pct(sbf["LOFO_VG"]))
chk("baseline single-best-fixed mean = 57.0%", 57.0, pct(lofo_mean(sbf)))
chk("random 75/25 RF = 89.6%", 89.6, pct(rfq["random_75_25"]))
chk("random 75/25 1-NN ablation = 62.8%", 62.8, pct(row(q, "1-NN ablation")["random_75_25"]))

print("=" * 90)
print("BLOCK D — Jun-20 brief: per-filter-N diagnostic (ml_pathA_qmc_tol6_diag_headline.csv)")
print("=" * 90)
d = pd.read_csv("ml_pathA_qmc_tol6_diag_headline.csv")
rfd = row(d, "RF 1-step (per-filter N)")
chk("per-filter-N RF CGMY = 74.8%", 74.8, pct(rfd["LOFO_CGMY"]))
chk("per-filter-N RF NIG  = 87.8%", 87.8, pct(rfd["LOFO_NIG"]))
chk("per-filter-N RF VG   = 2.4%", 2.4, pct(rfd["LOFO_VG"]))

print("=" * 90)
print("BLOCK E — Jun-20 brief: eps-sweep VG-LOFO (RF 1-step)")
print("=" * 90)
t4 = pd.read_csv("ml_pathA_tol4_headline.csv")
t8 = pd.read_csv("ml_pathA_tol8_headline.csv")
chk("eps=1e-4 VG-LOFO = 25.3%", 25.3, pct(row(t4, "RF 1-step")["LOFO_VG"]))
chk("eps=1e-6 VG-LOFO = 16.1%", 16.1, pct(rfq["LOFO_VG"]))
chk("eps=1e-8 VG-LOFO = 14.2%", 14.2, pct(row(t8, "RF 1-step")["LOFO_VG"]))

print("=" * 90)
print("BLOCK F — Jun-20 brief: no-filter dominance in best_filter_tol6 (dataset_pathA_v2_qmc.csv)")
print("=" * 90)
ds = pd.read_csv("dataset_pathA_v2_qmc.csv")
for model, claimed in [("CGMY", 92.0), ("NIG", 98.0), ("VG", 79.0)]:
    sub = ds[ds["model"] == model]
    frac = pct((sub["best_filter_tol6"] == "none").mean())
    chk(f"{model}: no-filter optimal share ~= {claimed:.0f}%", claimed, frac, tol=2.5)

print("=" * 90)
print("BLOCK G — E2 H1-rescue six-seed gate (ml_pathA_E2_verify.csv); VG/CGMY/NIG/mean in %")
print("=" * 90)
e2 = pd.read_csv("ml_pathA_E2_verify.csv")
def e2cfg(cfg):
    return e2[e2["config"] == cfg]
# 'drop' = the corrected feature set (family-specific decay_exponent/2 removed)
dropc = e2cfg("drop")
chk("E2 drop VG six-seed mean = 85.9%", 85.9, dropc["VG"].mean(), unit="%")
chk("E2 drop LOFO mean = 79.1%", 79.1, dropc["mean"].mean(), unit="%")
geq("E2 drop VG every seed >= 85.0%", 85.0, dropc["VG"].min(), unit="%")
geq("E2 drop LOFO mean every seed >= 77.9%", 77.9, dropc["mean"].min(), unit="%")
# 'replace' = drop + the family-agnostic cf_alg_order
repc = e2cfg("replace")
chk("E2 replace VG six-seed mean = 95.6%", 95.6, repc["VG"].mean(), unit="%")
chk("E2 replace LOFO mean = 81.6%", 81.6, repc["mean"].mean(), unit="%")
# 'base' = full feature set incl. family-specific decay (the falsified config).
# Six-seed mean is 14.8% / 53.7%; the 16.1% / 53.0% headline is the single-config
# LOFO from BLOCK C, not the six-seed mean — kept distinct here on purpose.
basec = e2cfg("base")
chk("E2 base VG six-seed mean = 14.8%", 14.8, basec["VG"].mean(), unit="%")
chk("E2 base LOFO mean = 53.7%", 53.7, basec["mean"].mean(), unit="%")

print("=" * 90)
print("BLOCK H — E1 cf_alg_order leakage controls, six-seed (ml_pathA_E1_verify2.csv); deltas in pp")
print("=" * 90)
e1 = pd.read_csv("ml_pathA_E1_verify2.csv")
def e1h(h):
    return e1[e1["holdout"] == h]
vgh = e1h("VG"); nigh = e1h("NIG")
# the real feature lift (the signal section 4.6 reports)
chk("E1 cf_alg_order VG lift = +26.6pp", 26.6, vgh["cf_minus_base_pp"].mean())
chk("E1 cf_alg_order NIG lift = +12.8pp", 12.8, nigh["cf_minus_base_pp"].mean())
geq("E1 cf_alg_order VG every seed >= +23pp", 23.0, vgh["cf_minus_base_pp"].min())
chk("E1 cf_alg_order NIG worst seed = +6.7pp", 6.7, nigh["cf_minus_base_pp"].min())
# control A: random-noise placebo column — lifts nothing
chk("E1 placebo (random noise) VG lift = +0.5pp", 0.5, vgh["placebo_minus_base_pp"].mean())
# control B: redundant one-hot copy of family identity already in base_feats
# (model_VG/CGMY/NIG) — lifts nothing, because base is already saturated with it
chk("E1 one-hot-dup VG lift = +0.2pp", 0.2, vgh["onehot_minus_base_pp"].mean())
chk("E1 one-hot-dup NIG lift = +0.5pp", 0.5, nigh["onehot_minus_base_pp"].mean())

print("=" * 90)
print("BLOCK I — E3 train-on-one transfer probe (ml_pathA_E3_probe.csv); within_tol %, config 'drop'")
print("=" * 90)
e3 = pd.read_csv("ml_pathA_E3_probe.csv")
e3d = e3[e3["config"] == "drop"]
def e3cell(tf, te):
    s = e3d[(e3d["train_fam"] == tf) & (e3d["test_fam"] == te)]
    return s["within_tol"].mean()
chk("E3 CGMY->VG = 98.3%", 98.3, e3cell("CGMY", "VG"), unit="%")
chk("E3 CGMY->NIG = 98.9%", 98.9, e3cell("CGMY", "NIG"), unit="%")
chk("E3 NIG->VG  = 72.3%", 72.3, e3cell("NIG", "VG"), unit="%")
chk("E3 VG->CGMY = 50.2%", 50.2, e3cell("VG", "CGMY"), unit="%")
chk("E3 VG->NIG  = 32.3%", 32.3, e3cell("VG", "NIG"), unit="%")
chk("E3 train VG->smooth mean = 41.3%", 41.3,
    (e3cell("VG", "CGMY") + e3cell("VG", "NIG")) / 2.0, unit="%")
chk("E3 train smooth->VG mean = 85.3%", 85.3,
    (e3cell("CGMY", "VG") + e3cell("NIG", "VG")) / 2.0, unit="%")

print("=" * 90)
print("BLOCK J — section 4.6 cf_alg_order per-family distribution (dataset_pathA_v2_qmc_E1.csv)")
print("=" * 90)
# The 4.6 leakage-control closing sentence cites these distinct-value counts and
# per-family ranges as direct evidence that cf_alg_order is a per-instance
# smoothness coordinate, not a covert family code. Re-derive them from the raw
# feature column so the prose numbers are deterministically gated, not just
# oracle-recomputed once.
e1ds = pd.read_csv("dataset_pathA_v2_qmc_E1.csv")
def cf_stats(model):
    s = e1ds[e1ds["model"] == model]["cf_alg_order"]
    return len(s), s.nunique(), s.min(), s.max()
for model, n_claim, nu_claim in [("VG", 4944, 4944), ("CGMY", 4900, 4483), ("NIG", 4938, 4938)]:
    n, nu, lo, hi = cf_stats(model)
    chk(f"{model}: cf_alg_order instance count = {n_claim}", n_claim, n, tol=0.5, unit="N")
    chk(f"{model}: cf_alg_order distinct values = {nu_claim}", nu_claim, nu, tol=0.5, unit="N")
# prose ranges: "about 0.2 to 53 (VG), 0 to 390 (CGMY), 0.9 to 298 (NIG)"
for model, lo_claim, hi_claim, lo_tol, hi_tol in [
    ("VG", 0.2, 53.0, 0.1, 0.5), ("CGMY", 0.0, 390.0, 0.05, 0.5), ("NIG", 0.9, 298.0, 0.1, 1.0)]:
    _, _, lo, hi = cf_stats(model)
    chk(f"{model}: cf_alg_order min ~= {lo_claim}", lo_claim, lo, tol=lo_tol, unit="val")
    chk(f"{model}: cf_alg_order max ~= {hi_claim:.0f}", hi_claim, hi, tol=hi_tol, unit="val")

print("=" * 90)
print("BLOCK K — section 4.6 E1 A/B headline table (ml_pathA_E1_headline.csv): base / +cf_alg_order / delta")
print("=" * 90)
# The 4.6 E1 table (thesis lines 225-234) is the anchor of the E1 result: RF
# with the base features vs base+cf_alg_order, in unified-N and per-filter-N
# modes, across all three LOFO folds + the mean. Re-derive every cell of it.
e1ab = pd.read_csv("ml_pathA_E1_headline.csv")
def e1ab_row(mode, split):
    r = e1ab[(e1ab["mode"] == mode) & (e1ab["split"] == split)].iloc[0]
    return pct(r["RF_base"]), pct(r["RF_smooth"]), r["delta_pp"]
# (mode, split, label, base_claim, add_claim, delta_claim) — values as written in the prose
E1_TABLE = [
    ("unified-N",    "LOFO_VG",   "uniN VG",   16.1, 39.4,  23.3),
    ("unified-N",    "LOFO_NIG",  "uniN NIG",  74.0, 91.0,  17.0),
    ("unified-N",    "LOFO_CGMY", "uniN CGMY", 68.8, 68.6,  -0.2),
    ("unified-N",    "LOFO_mean", "uniN mean", 53.0, 66.3,  13.4),
    ("per-filter-N", "LOFO_VG",   "pfN VG",    17.6, 37.5,  19.9),
    ("per-filter-N", "LOFO_NIG",  "pfN NIG",   74.0, 92.1,  18.1),
    ("per-filter-N", "LOFO_CGMY", "pfN CGMY",  70.1, 68.3,  -1.8),
    ("per-filter-N", "LOFO_mean", "pfN mean",  53.9, 66.0,  12.1),
]
for mode, split, lab, base_c, add_c, dlt_c in E1_TABLE:
    base, add, dlt = e1ab_row(mode, split)
    chk(f"E1 {lab} base = {base_c}%", base_c, base)
    chk(f"E1 {lab} +cf_alg_order = {add_c}%", add_c, add)
    chk(f"E1 {lab} delta = {dlt_c:+.1f}pp", dlt_c, dlt)

print("=" * 90)
print("BLOCK L — section 4.7 central E2 A/B table (ml_pathA_E2_verify.csv): the H1-rescue result")
print("=" * 90)
# The 4.7 table (thesis lines 248-253) is the headline of the whole repair: four
# feature configurations (base / +cf_alg_order=E1 / drop decay / replace) as six-seed
# means on the SAME LOFO folds, per family + LOFO mean + margin over single-best-fixed.
# BLOCK G gated only VG and the LOFO mean for base/drop/replace; here we gate EVERY
# cell of the table, including the CGMY/NIG per-family columns, the whole 'add' row,
# and the margin column. The margin is traced live to the gated SBF mean (BLOCK C),
# not a hardcoded constant, so the two tables are cross-linked.
e2v = pd.read_csv("ml_pathA_E2_verify.csv")
sbf_mean = pct(lofo_mean(sbf))   # = 57.0%, the single-best-fixed LOFO mean from BLOCK C
chk("E2 table SBF mean is the BLOCK-C baseline = 57.0%", 57.0, sbf_mean, unit="%")
def e2v_means(cfg):
    s = e2v[e2v["config"] == cfg]
    return s["VG"].mean(), s["CGMY"].mean(), s["NIG"].mean(), s["mean"].mean()
# (config, label, VG, CGMY, NIG, mean, margin) — values exactly as written in the prose table
E2_TABLE = [
    ("base",    "base",     14.8, 68.1, 78.2, 53.7,  -3.3),
    ("add",     "+E1",      41.4, 68.5, 91.0, 67.0, +10.0),
    ("drop",    "drop",     85.9, 70.4, 81.0, 79.1, +22.1),
    ("replace", "replace",  95.6, 71.9, 77.3, 81.6, +24.6),
]
for cfg, lab, vg_c, cg_c, ng_c, mn_c, mg_c in E2_TABLE:
    vg, cg, ng, mn = e2v_means(cfg)
    chk(f"E2 {lab} VG = {vg_c}%",   vg_c, vg,   unit="%")
    chk(f"E2 {lab} CGMY = {cg_c}%", cg_c, cg,   unit="%")
    chk(f"E2 {lab} NIG = {ng_c}%",  ng_c, ng,   unit="%")
    chk(f"E2 {lab} LOFO mean = {mn_c}%", mn_c, mn, unit="%")
    chk(f"E2 {lab} margin vs SBF = {mg_c:+.1f}pp", mg_c, mn - sbf_mean)

print("=" * 90)
print("BLOCK M — E4 construct validity (ml_pathA_E4_construct.csv + _summary.csv), eps=1e-6")
print("=" * 90)
from scipy.stats import spearmanr as _spr
e4 = pd.read_csv("ml_pathA_E4_construct.csv")
e4vg = e4[e4["model"] == "VG"]
chk("E4 VG rho(cf_alg_order, 2T/nu) ~ 0.999", 0.999,
    float(_spr(e4vg["cf_alg_order"], e4vg["alg_order_analytic"]).statistic), tol=0.01, unit="rho")
for _fam, _cl in (("VG", -0.88), ("NIG", -0.68), ("CGMY", -0.39)):
    _sub = e4[e4["model"] == _fam]
    _r = float(_spr(_sub["cf_alg_order"], _sub["best_N_tol6"]).statistic)
    chk(f"E4 {_fam} rho(cf_alg_order, best_N_tol6) ~ {_cl}", _cl, _r, tol=0.03, unit="rho")
for _fam, _cl in (("VG", 5.5), ("CGMY", 37.5), ("NIG", 67.5)):
    _m = float(e4[e4["model"] == _fam]["cf_alg_order"].median())
    chk(f"E4 {_fam} cf_alg_order median ~ {_cl}", _cl, _m, tol=1.0, unit="cf")
e4s = pd.read_csv("ml_pathA_E4_summary.csv")
def _e4sv(a, f, s):
    _r = e4s[(e4s.analysis == a) & (e4s.family == f) & (e4s.statistic == s)]
    return float(_r.iloc[0]["value"])
chk("E4 family-from-cf_alg_order CV acc ~ 56%", 55.5, 100.0 * _e4sv("D_family_proxy", "all", "cv_acc_full_tree"), tol=1.0, unit="%")
chk("E4 VG-in-CGMY IQR overlap ~ 44%", 44.3, 100.0 * _e4sv("D_iqr_overlap", "VG_in_CGMY", "frac"), tol=1.0, unit="%")

print("=" * 90)
print("BLOCK N — council round-2 additions: E3 base aggregates (C1) + MLP in-distribution (C5)")
print("=" * 90)
_e3 = pd.read_csv("ml_pathA_E3_probe.csv")
_b = _e3[_e3["config"] == "base"]
_b_vg2s = float(_b[_b.train_fam == "VG"]["within_tol"].mean())
_b_s2vg = float(_b[_b.test_fam == "VG"]["within_tol"].mean())
chk("E3 base VG->smooth ~ 30.8%", 30.8, _b_vg2s, unit="%")
chk("E3 base smooth->VG ~ 42.7%", 42.7, _b_s2vg, unit="%")
chk("E3 base asymmetry gap ~ 11.8pp", 11.8, _b_s2vg - _b_vg2s)
_pilot = pd.read_csv("ml_tol6_results.csv")
chk("pilot MLP within-tol ~ 83.4%", 83.4, pct(row(_pilot, "NN 2-step")["within_tol_frac"]), unit="%")
_pa = pd.read_csv("ml_pathA_qmc_tol6_headline.csv")
chk("Path-A MLP random-split ~ 89.7%", 89.7, pct(_pa[_pa["method"] == "MLP 1-step"].iloc[0]["random_75_25"]), unit="%")

print("=" * 90)
print("BLOCK O — council round-3: 1-NN LOFO adjudication of H2 (C3)")
print("=" * 90)
_pao = pd.read_csv("ml_pathA_qmc_tol6_headline.csv")
def _mrow(meth):
    return _pao[_pao["method"] == meth].iloc[0]
_nn = _mrow("1-NN ablation"); _rfo = _mrow("RF 1-step")
_nn_mean = (_nn["LOFO_CGMY"] + _nn["LOFO_NIG"] + _nn["LOFO_VG"]) / 3.0
chk("1-NN LOFO mean ~ 10.2%", 10.2, pct(_nn_mean), unit="%")
chk("1-NN LOFO VG ~ 19.6%", 19.6, pct(_nn["LOFO_VG"]), unit="%")
chk("RF-minus-1NN CGMY ~ 61.9pp", 61.9, pct(_rfo["LOFO_CGMY"] - _nn["LOFO_CGMY"]))
chk("RF-minus-1NN NIG ~ 69.9pp", 69.9, pct(_rfo["LOFO_NIG"] - _nn["LOFO_NIG"]))

print("=" * 90)
print("BLOCK P — dual-oracle v3 relabel (dual_oracle_pathA_v2_full_audit.csv + v3 dataset)")
print("=" * 90)
_aud = pd.read_csv("dual_oracle_pathA_v2_full_audit.csv")
chk("dual-oracle audit rows = 14782", 14782, float(len(_aud)))
chk("dual-oracle accepted rate ~ 93.7%", 93.7, 100.0 * float(_aud["accepted"].mean()), tol=0.1, unit="%")
_v3 = pd.read_csv("dataset_pathA_v3_dual_oracle.csv")
chk("v3 rows = 13852 (14782 - 928 rejected - 2 unreachable)", 13852, float(len(_v3)))
chk("v3 headline labels changed = 2 (VG only)", 2.0, float(_v3["label_changed_tol6"].sum()))
chk("v3 non-VG headline labels changed = 0", 0.0,
    float(_v3[_v3["model"] != "VG"]["label_changed_tol6"].sum()))
chk("v3 legacy-vs-fourier median gap (VG) < 1e-9", 0.0,
    float(_aud[_aud["model"] == "VG"]["legacy_vs_fourier"].median()), tol=1e-9)

print("=" * 90)
print("BLOCK Q — v3 dual-oracle six-seed verify (ml_pathA_v3_verify.csv + ml_pathA_v3_sbf.csv)")
print("=" * 90)
_v3v = pd.read_csv("ml_pathA_v3_verify.csv")
def _v3c(cfg, col, agg):
    s = _v3v[_v3v["config"] == cfg][col]
    return float(s.mean() if agg == "mean" else s.min())
chk("v3 drop LOFO mean ~ 82.2%", 82.2, _v3c("drop", "mean", "mean"), unit="%")
chk("v3 drop LOFO min ~ 81.1%", 81.1, _v3c("drop", "mean", "min"), unit="%")
chk("v3 drop VG mean ~ 87.2%", 87.2, _v3c("drop", "VG", "mean"), unit="%")
chk("v3 replace LOFO mean ~ 82.3%", 82.3, _v3c("replace", "mean", "mean"), unit="%")
chk("v3 replace VG mean ~ 92.3%", 92.3, _v3c("replace", "VG", "mean"), unit="%")
chk("v3 base LOFO mean ~ 60.3% (fails 75 bar)", 60.3, _v3c("base", "mean", "mean"), unit="%")
_sbf3 = pd.read_csv("ml_pathA_v3_sbf.csv")
chk("v3 single-best-fixed LOFO mean ~ 60.6%", 60.6, float(_sbf3["mean"].iloc[0]), unit="%")

print("=" * 90)
print("BLOCK R — six-seed dispersion of single-seed headlines (ml_pathA_seed_dispersion.csv)")
print("=" * 90)
_dsp = pd.read_csv("ml_pathA_seed_dispersion.csv")
chk("dispersion rows = 6 seeds", 6, float(len(_dsp)))
chk("random-split RF six-seed mean ~ 89.1%", 89.1, float(_dsp["rs_RF"].mean()), unit="%")
chk("random-split RF six-seed min ~ 88.5%", 88.5, float(_dsp["rs_RF"].min()), unit="%")
chk("random-split 1-NN six-seed mean ~ 62.9%", 62.9, float(_dsp["rs_1NN"].mean()), unit="%")
chk("diag LOFO six-seed mean ~ 55.4%", 55.4, float(_dsp["diag_mean"].mean()), unit="%")
chk("diag VG six-seed mean ~ 2.2%", 2.2, float(_dsp["diag_VG"].mean()), unit="%")
chk("seed-0 rs_RF matches published 89.6", 89.6,
    float(_dsp[_dsp["seed"] == 20260513]["rs_RF"].iloc[0]), unit="%")

print("=" * 90)
print("BLOCK S — H1' confirmatory run at pre-registered scale (ml_pathA_h1prime.csv)")
print("=" * 90)
_h1p = pd.read_csv("ml_pathA_h1prime.csv")
chk("H1' rows = 6 seeds", 6, float(len(_h1p)))
chk("H1' six-seed LOFO mean ~ 71.7% (tie band)", 71.7, float(_h1p["mean"].mean()), unit="%")
chk("H1' six-seed LOFO min ~ 71.1%", 71.1, float(_h1p["mean"].min()), unit="%")
chk("H1' verdict is TIE: mean in [70,72)", 1.0,
    float(70.0 <= _h1p["mean"].mean() < 72.0))
chk("H1' VG fold mean ~ 77.5%", 77.5, float(_h1p["VG"].mean()), unit="%")
chk("H1' CGMY fold mean ~ 82.8%", 82.8, float(_h1p["CGMY"].mean()), unit="%")
chk("H1' NIG fold mean ~ 54.7%", 54.7, float(_h1p["NIG"].mean()), unit="%")
from pathA_evaluate import egp_self_test as _egp_st
_bs, _fftp, _egperr = _egp_st()
chk("repaired EGP vs analytic BS limit < 1e-6", 0.0, float(_egperr), tol=1e-6)

print("=" * 90)
print("BLOCK T — v4/v5 full-scale generation, audit, and relabel counts")
print("=" * 90)
_v4 = pd.read_csv("dataset_pathA_v4_full.csv", usecols=["model"])
chk("v4 rows = 90000", 90000, float(len(_v4)))
for _fam in ("VG", "CGMY", "NIG"):
    chk(f"v4 {_fam} = 30000", 30000, float((_v4["model"] == _fam).sum()))
_a4 = pd.read_csv("dual_oracle_pathA_v4_full_audit.csv")
chk("v4 audit accepted = 84135 (93.48%)", 84135, float(_a4["accepted"].sum()))
chk("v4 audit VG median legacy-vs-fourier ~ 2.4e-11", 0.0,
    float(_a4[_a4["model"] == "VG"]["legacy_vs_fourier"].median()), tol=1e-10)
_v5 = pd.read_csv("dataset_pathA_v5_dual_oracle.csv",
                  usecols=["model", "label_changed_tol6", "s_analytic", "cgmy_Y", "cf_alg_order"])
chk("v5 rows = 84134 (84135 accepted - 1 unreachable)", 84134, float(len(_v5)))
chk("v5 label changes = 17 (0.020%)", 17, float(_v5["label_changed_tol6"].sum()))
chk("v5 VG label changes = 15", 15,
    float(_v5[_v5["model"] == "VG"]["label_changed_tol6"].sum()))
_cg = _v5[_v5["model"] == "CGMY"]
chk("s_analytic max deviation from (2-Y)/2 < 1e-12", 0.0,
    float((_cg["s_analytic"] - (2.0 - _cg["cgmy_Y"]) / 2.0).abs().max()), tol=1e-12)
chk("cf_alg_order saturation = 2330 CGMY rows", 2330,
    float(((_cg["cf_alg_order"] == 0.0)).sum()))

print("=" * 90)
print("BLOCK U — H1' bootstrap CIs (ml_pathA_h1prime_ci.csv, hits file)")
print("=" * 90)
_ci = pd.read_csv("ml_pathA_h1prime_ci.csv")
chk("CI rows = 6 seeds", 6, float(len(_ci)))
chk("max CI half-width ~ 0.31pp (<< 1.5pp MDE)", 0.31, float(_ci["half_width"].max()), tol=0.02)
chk("worst lower bound ~ 70.77%", 70.77, float(_ci["ci_lower"].min()), tol=0.05, unit="%")
chk("best lower bound ~ 72.03%", 72.03, float(_ci["ci_lower"].max()), tol=0.05, unit="%")
chk("seeds with lower bound >= 72 = 1 of 6", 1.0, float((_ci["ci_lower"] >= 72.0).sum()))
chk("all lower bounds >= 70 (tie floor holds)", 1.0, float((_ci["ci_lower"] >= 70.0).all()))
_h1p2 = pd.read_csv("ml_pathA_h1prime.csv")
chk("CI point means match the H1' run (tol 1e-9)", 0.0,
    float((_ci.sort_values("seed")["mean"].to_numpy()
           - _h1p2.sort_values("seed")["mean"].to_numpy()).max()), tol=1e-9)

print("=" * 90)
print("BLOCK V — Meixner out-of-catalogue probe (ml_pathA_meixner_probe.csv)")
print("=" * 90)
_mx = pd.read_csv("ml_pathA_meixner_probe.csv")
chk("Meixner eligible rows = 445 (of 480 drawn)", 445, float(len(_mx)), tol=0)
chk("Meixner H1' rule within-tol = 69.9%", 69.9, 100 * float(_mx["hit"].mean()), tol=0.05, unit="%")
chk("Meixner 1-NN within-tol = 55.1%", 55.1, 100 * float(_mx["knn_hit"].mean()), tol=0.05, unit="%")
chk("Meixner single-best-fixed within-tol = 54.4%", 54.4, 100 * float(_mx["sbf_hit"].mean()), tol=0.05, unit="%")
_mx["third"] = pd.qcut(_mx["cf_alg_order"], 3, labels=[0, 1, 2])
_mxt = _mx.groupby("third", observed=True)[["hit", "knn_hit"]].mean() * 100
chk("Meixner slow-decay third, rule = 50.3%", 50.3, float(_mxt.loc[0, "hit"]), tol=0.05, unit="%")
chk("Meixner middle third, rule = 79.1%", 79.1, float(_mxt.loc[1, "hit"]), tol=0.05, unit="%")
chk("Meixner fast-decay third, rule = 80.4%", 80.4, float(_mxt.loc[2, "hit"]), tol=0.05, unit="%")
chk("Meixner fast-decay third, 1-NN = 89.9%", 89.9, float(_mxt.loc[2, "knn_hit"]), tol=0.05, unit="%")
chk("Meixner slow-decay third, 1-NN = 20.1%", 20.1, float(_mxt.loc[0, "knn_hit"]), tol=0.05, unit="%")

print("=" * 90)
print("BLOCK W — checks of the H1' rule, Section 4.13 (ml_review_*.csv)")
print("=" * 90)
_tx = pd.read_csv("ml_review_failure_taxonomy.csv")
_txs = _tx.groupby("fold")[["n_miss", "miss_filter_unreachable", "miss_N_below_first", "miss_N_at_or_above_first"]].sum()
chk("4.13.1 misses pooled = 143,135", 143135, float(_txs["n_miss"].sum()), tol=0, unit="n")
chk("4.13.1 N below first = 141,625", 141625, float(_txs["miss_N_below_first"].sum()), tol=0, unit="n")
chk("4.13.1 below share all = 98.9%", 98.9, 100 * _txs["miss_N_below_first"].sum() / _txs["n_miss"].sum(), tol=0.05, unit="%")
for _f, _v in (("VG", 97.7), ("CGMY", 98.3), ("NIG", 99.8)):
    chk(f"4.13.1 below share {_f} = {_v}%", _v, 100 * _txs.loc[_f, "miss_N_below_first"] / _txs.loc[_f, "n_miss"], tol=0.05, unit="%")
chk("4.13.1 unreachable = 654", 654, float(_txs["miss_filter_unreachable"].sum()), tol=0, unit="n")
chk("4.13.1 at/above first = 856", 856, float(_txs["miss_N_at_or_above_first"].sum()), tol=0, unit="n")
_rw = pd.read_csv("ml_review_h1p_rows.csv.gz")
_aa = _rw[~_rw["hit"] & (_rw["first_N_chosen"] > 0) & (_rw["pred_N"] >= _rw["first_N_chosen"])]
chk("4.13.1 at/above misses below stable = 775", 775,
    float(((_aa["stable_N_chosen"] < 0) | (_aa["pred_N"] < _aa["stable_N_chosen"])).sum()), tol=0, unit="n")
_mm = _rw[~_rw["hit"] & (_rw["first_N_chosen"] > 0)]
for _f, _v in (("VG", 0.52), ("CGMY", 0.67), ("NIG", 0.67)):
    _x = _mm[_mm["fold"] == _f]
    chk(f"4.13.1 median pred/first among misses {_f} = {_v}", _v, float((_x["pred_N"] / _x["first_N_chosen"]).median()), tol=0.005, unit="ratio")
_vb = _mm[(_mm["fold"] == "VG") & (_mm["pred_N"] < _mm["first_N_chosen"])]
chk("4.13.5 VG below-first misses choosing exp_p6 = 68.0%", 68.0, 100 * float((_vb["pred_filter"] == "exp_p6").mean()), tol=0.05, unit="%")

_qv = pd.read_csv("ml_review_quantile_val.csv").groupby(["validation", "q"])["decision_coverage"].mean()
_qt = pd.read_csv("ml_review_quantile_test.csv")
_qtm = _qt.groupby("q")[["decision_coverage", "within_tol", "mean_N"]].mean()
chk("4.13.2 random-20% coverage q=0.90 = 94.9", 94.9, float(_qv.loc[("random 20% of training families", 0.90)]), tol=0.05, unit="%")
chk("4.13.2 inner-LOFO coverage q=0.90 = 74.3", 74.3, float(_qv.loc[("inner leave-one-family-out", 0.90)]), tol=0.05, unit="%")
chk("4.13.2 inner-LOFO coverage q=0.99 = 79.1", 79.1, float(_qv.loc[("inner leave-one-family-out", 0.99)]), tol=0.05, unit="%")
chk("4.13.2 held-out coverage q=0.90 = 71.8", 71.8, float(_qtm.loc[0.90, "decision_coverage"]), tol=0.05, unit="%")
chk("4.13.2 held-out coverage q=0.99 = 82.4", 82.4, float(_qtm.loc[0.99, "decision_coverage"]), tol=0.05, unit="%")
chk("4.13.2 held-out within-tol q=0.99 = 82.3", 82.3, float(_qtm.loc[0.99, "within_tol"]), tol=0.05, unit="%")
chk("4.13.2 held-out mean N q=0.90 = 195.0", 195.0, float(_qtm.loc[0.90, "mean_N"]), tol=0.05, unit="N")
_qn = _qt[(_qt["q"] == 0.90) & (_qt["fold"] == "NIG")][["mean_filter_coverage", "decision_coverage"]].mean()
chk("4.13.2 NIG mean filter coverage = 87.9", 87.9, float(_qn["mean_filter_coverage"]), tol=0.05, unit="%")
chk("4.13.2 NIG decision coverage = 54.6", 54.6, float(_qn["decision_coverage"]), tol=0.05, unit="%")
chk("4.13.2 q=0.90 reproduces H1' six-seed mean 71.7", 71.7,
    float(_qt[_qt["q"] == 0.90].groupby("seed")["within_tol"].mean().mean()), tol=0.05, unit="%")

_nm = pd.read_csv("ml_review_nonmono.csv").set_index(["family", "filter"])
_lo = "label-optimal filter"
chk("4.13.3 non-monotone label-optimal all = 1,029", 1029, float(_nm.loc[("all", _lo), "nonmonotone"]), tol=0, unit="n")
chk("4.13.3 non-monotone all = 1.22%", 1.22, float(_nm.loc[("all", _lo), "nonmonotone_pct"]), tol=0.005, unit="%")
for _f, _n, _p in (("VG", 758, 2.70), ("CGMY", 198, 0.71), ("NIG", 73, 0.26)):
    chk(f"4.13.3 non-monotone {_f} = {_n}", _n, float(_nm.loc[(_f, _lo), "nonmonotone"]), tol=0, unit="n")
    chk(f"4.13.3 non-monotone {_f} = {_p}%", _p, float(_nm.loc[(_f, _lo), "nonmonotone_pct"]), tol=0.005, unit="%")
chk("4.13.3 no stable threshold = 31", 31, float(_nm.loc[("all", _lo), "no_stable_threshold_up_to_4096"]), tol=0, unit="n")
chk("4.13.3 no stable threshold VG = 24", 24, float(_nm.loc[("VG", _lo), "no_stable_threshold_up_to_4096"]), tol=0, unit="n")
chk("4.13.3 median stable/first = 2.0", 2.0, float(_nm.loc[("all", _lo), "median_stable_over_first"]), tol=0, unit="ratio")
for _f, _p in (("none", 1.19), ("exp_p4", 0.04), ("exp_p6", 0.31)):
    chk(f"4.13.3 non-monotone pairs {_f} = {_p}%", _p, float(_nm.loc[("all", _f), "nonmonotone_pct"]), tol=0.005, unit="%")
_nl = pd.read_csv("ml_review_nonmono_labels.csv").iloc[0]
chk("4.13.3 label N changes = 912", 912, float(_nl["label_N_changes"]), tol=0, unit="n")
chk("4.13.3 label filter changes = 450", 450, float(_nl["label_filter_changes"]), tol=0, unit="n")

_cs = pd.read_csv("ml_review_costs.csv")
_cs = _cs[_cs["family"] != "all"].groupby("method")[["within_tol", "mean_N", "mean_time_us"]].mean()
for _m, _w, _t in (("fixed none, N=256", 89.4, 51), ("fixed none, N=512", 95.6, 74),
                   ("fixed none, N=1024", 98.8, 115), ("fixed none, N=1536", 99.7, 156),
                   ("fixed exp_p6, N=1024", 99.5, 129),
                   ("adaptive doubling none, stop |dP|<1e-06", 99.9, 174),
                   ("adaptive doubling none, stop |dP|<1e-07", 100.0, 208),
                   ("adaptive doubling exp_p6, stop |dP|<1e-06", 100.0, 327),
                   ("H1' learned (6 seeds), batch prediction", 71.7, 195),
                   ("H1' learned (6 seeds), single option", 71.7, 35568),
                   ("oracle first-success (filter, N), not available in practice", 100.0, 40)):
    chk(f"4.13.4 {_m[:40]} within-tol", _w, float(_cs.loc[_m, "within_tol"]), tol=0.05, unit="%")
    chk(f"4.13.4 {_m[:40]} time", _t, float(_cs.loc[_m, "mean_time_us"]), tol=0.5, unit="us")
chk("4.13.4 adaptive none mean N = 374", 374, float(_cs.loc["adaptive doubling none, stop |dP|<1e-06", "mean_N"]), tol=0.5, unit="N")
chk("4.13.4 oracle mean N = 127", 127, float(_cs.loc["oracle first-success (filter, N), not available in practice", "mean_N"]), tol=0.5, unit="N")
_ca = pd.read_csv("ml_review_costs.csv")
_ad = _ca[_ca["method"] == "adaptive doubling none, stop |dP|<1e-06"].set_index("family")["within_tol"]
geq("4.13.4 adaptive none >= 99.8% on every family", 99.8, float(_ad.drop("all").min()), tol=0.01, unit="%")
_tm = pd.read_csv("ml_review_timing.csv")
_cos = _tm[_tm["component"] == "COS price (none)"].set_index("N")["median_us"]
chk("4.13.4 COS none N=24 = 31 us", 31, float(_cos.loc[24.0]), tol=0.5, unit="us")
chk("4.13.4 COS none N=4096 = 405 us", 405, float(_cos.loc[4096.0]), tol=0.5, unit="us")
_tmi = _tm.set_index("component")["median_us"]
chk("4.13.4 cf_alg_order = 28 us", 28, float(_tmi["feature cf_alg_order"]), tol=0.5, unit="us")
chk("4.13.4 forest batch = 121 us", 121, float(_tmi["H1' forest prediction, batch of 10,000 (per option)"]), tol=0.5, unit="us")
chk("4.13.4 forest single = 35 ms", 35, float(_tmi["H1' forest prediction, single option"]) / 1000, tol=0.5, unit="ms")

_ab = pd.read_csv("ml_review_ablations.csv")
_abm = _ab.groupby("variant")[["VG", "CGMY", "NIG", "mean", "VG_mean_N", "NIG_mean_N"]].mean()
chk("ablations: six seeds per variant (base: 3)", 33, float(len(_ab)), tol=0, unit="rows")
for _v, _vals in (("no_s_analytic", (98.4, 82.8, 86.9, 89.4)),
                  ("catalogue_none_exp_p6", (77.9, 82.8, 54.7, 71.8)),
                  ("catalogue_none_only", (87.7, 82.8, 54.6, 75.0)),
                  ("stable_labels", (77.7, 82.9, 54.9, 71.8)),
                  ("N_rounded_up_to_grid", (77.8, 83.0, 55.2, 72.0))):
    for _c, _x in zip(("VG", "CGMY", "NIG", "mean"), _vals):
        chk(f"4.13.6 {_v} {_c} = {_x}", _x, float(_abm.loc[_v, _c]), tol=0.05, unit="%")
_ns = _ab[_ab["variant"] == "no_s_analytic"]["mean"]
chk("4.13.6 no_s_analytic seed min = 89.3", 89.3, float(_ns.min()), tol=0.05, unit="%")
chk("4.13.6 no_s_analytic mean N VG = 432.2", 432.2, float(_abm.loc["no_s_analytic", "VG_mean_N"]), tol=0.05, unit="N")
chk("4.13.6 no_s_analytic mean N NIG = 103.8", 103.8, float(_abm.loc["no_s_analytic", "NIG_mean_N"]), tol=0.05, unit="N")
_bN = _rw.groupby("fold")["pred_N"].mean()
chk("4.13.6 base mean N VG = 287.5", 287.5, float(_bN["VG"]), tol=0.05, unit="N")
chk("4.13.6 base mean N NIG = 65.8", 65.8, float(_bN["NIG"]), tol=0.05, unit="N")

_sd = pd.read_csv("ml_review_selection_dist.csv").groupby(["fold", "filter"])["share"].mean()
for _f, _fl, _v in (("VG", "none", 69.4), ("VG", "exp_p6", 30.2), ("CGMY", "none", 91.5), ("CGMY", "exp_p6", 8.5),
                    ("NIG", "none", 99.9), ("NIG", "exp_p6", 0.1)):
    chk(f"4.13.5 H1' selections {_f} {_fl} = {_v}%", _v, float(_sd.loc[(_f, _fl)]), tol=0.05, unit="%")
_v5 = pd.read_csv("dataset_pathA_v5_dual_oracle.csv",
                  usecols=["model", "best_filter_tol4", "best_filter_tol6", "best_filter_tol8", "best_filter_tol10",
                           "fejer_N", "exp_p2_N", "lanczos_N", "raised_cos_N", "none_N", "exp_p4_N", "exp_p6_N",
                           "vandeven_p4_N", "erfclog_p4_N"])
_l6 = _v5["best_filter_tol6"].value_counts(normalize=True) * 100
chk("4.13.5 label none = 92.56%", 92.56, float(_l6["none"]), tol=0.005, unit="%")
chk("4.13.5 label exp_p6 = 7.28%", 7.28, float(_l6["exp_p6"]), tol=0.005, unit="%")
chk("4.13.5 other seven = 0.16%", 0.16, float(100 - _l6["none"] - _l6["exp_p6"]), tol=0.005, unit="%")
_lf = pd.crosstab(_v5["model"], _v5["best_filter_tol6"], normalize="index") * 100
for _f, _v in (("VG", 16.0), ("CGMY", 5.3), ("NIG", 0.5)):
    chk(f"4.13.5 exp_p6 optimal {_f} = {_v}%", _v, float(_lf.loc[_f, "exp_p6"]), tol=0.05, unit="%")
for _t, _n, _e in (("tol4", 96.4, 2.7), ("tol8", 91.6, 8.3), ("tol10", 97.4, 2.6)):
    _lt = _v5[f"best_filter_{_t}"].value_counts(normalize=True) * 100
    chk(f"4.13.5 {_t} none = {_n}%", _n, float(_lt["none"]), tol=0.05, unit="%")
    chk(f"4.13.5 {_t} exp_p6 = {_e}%", _e, float(_lt["exp_p6"]), tol=0.05, unit="%")
for _c, _v in (("fejer_N", 0.0), ("exp_p2_N", 0.2), ("lanczos_N", 1.3), ("raised_cos_N", 1.1)):
    chk(f"4.13.5 reachable {_c} = {_v}%", _v, 100 * float((_v5[_c] > 0).mean()), tol=0.05, unit="%")
_fc = [c for c in _v5.columns if c.endswith("_N")]
chk("4.13.5 reachable filters per row = 4.8", 4.8, float((_v5[_fc] > 0).sum(axis=1).mean()), tol=0.05, unit="n")

_mxr = pd.read_csv("ml_review_meixner.csv").set_index("method")["within_tol"]
chk("4.13.6 Meixner re-score planned rule = 69.9%", 69.9, float(_mxr["H1' rule, planned features"]), tol=0.05, unit="%")
chk("4.13.6 Meixner without s_analytic = 76.0%", 76.0, float(_mxr["H1' rule without s_analytic"]), tol=0.05, unit="%")

import math as _math
from pathA_evaluate import make_chf_cum as _mcc
def _min_b(_df):
    _m = float("inf")
    for _, _r in _df.iterrows():
        _, (_c1, _c2, _c4) = _mcc(_r)
        _m = min(_m, _c1 + 10 * _math.sqrt(abs(_c2) + _math.sqrt(abs(_c4))) + _math.log(_r["S0"] / _r["K"]))
    return _m
chk("3.1 smallest truncation endpoint b, v2 = 0.30", 0.30, _min_b(pd.read_csv("dataset_pathA_v2_qmc.csv")), tol=0.005, unit="")
chk("3.1 smallest truncation endpoint b, v3 = 0.31", 0.31, _min_b(pd.read_csv("dataset_pathA_v3_dual_oracle.csv")), tol=0.005, unit="")
chk("3.1 smallest truncation endpoint b, v5 = 0.25", 0.25, _min_b(pd.read_csv("dataset_pathA_v5_dual_oracle.csv")), tol=0.005, unit="")
import pathA_meixner_probe as _M
_mxb = float("inf")
for _, _r in pd.read_csv("ml_pathA_meixner_probe.csv").iterrows():
    _p = _M.MeixnerParams(alpha=_r["mx_alpha"], beta=_r["mx_beta"], delta=_r["mx_delta"])
    _c1, _c2, _c4 = _M.meixner_cumulants(_r["T"], _p, _r["r"])
    _mxb = min(_mxb, _c1 + 10 * _math.sqrt(abs(_c2) + _math.sqrt(abs(_c4))) + _math.log(_r["S0"] / _r["K"]))
chk("3.1 smallest truncation endpoint b, Meixner = 0.33", 0.33, _mxb, tol=0.005, unit="")

_lx = pd.read_csv("ml_pathA_h1prime_linux.csv"); _mc = pd.read_csv("ml_pathA_h1prime.csv")
chk("4.13.7 Linux six-seed mean = 71.8%", 71.8, float(_lx["mean"].mean()), tol=0.05, unit="%")
chk("4.13.7 Linux seed min = 70.8%", 70.8, float(_lx["mean"].min()), tol=0.05, unit="%")
chk("4.13.7 Linux seed max = 72.4%", 72.4, float(_lx["mean"].max()), tol=0.05, unit="%")
_dd = (_lx.set_index("seed")["mean"] - _mc.set_index("seed")["mean"])
chk("4.13.7 Linux-mac per-seed min diff = -0.2", -0.2, float(_dd.min()), tol=0.05, unit="pp")
chk("4.13.7 Linux-mac per-seed max diff = +0.5", 0.5, float(_dd.max()), tol=0.05, unit="pp")
for _f, _x in (("VG", 77.5), ("CGMY", 82.8), ("NIG", 55.0)):
    chk(f"4.13.7 Linux fold mean {_f} = {_x}%", _x, float(_lx[_f].mean()), tol=0.05, unit="%")
_pl = pd.read_csv("ml_review_platform.csv").set_index("check")["value"]
chk("4.13.7 Linux Meixner = 70.1%", 70.1, float(_pl["meixner_within_tol"]), tol=0.05, unit="%")

print("=" * 90)
print("BLOCK X — second supervisor review (REVIEW2_RESULTS.md, ml_review2_*.csv)")
print("=" * 90)
import numpy as _np
from scipy.stats import spearmanr as _spr
_v5 = pd.read_csv("dataset_pathA_v5_dual_oracle.csv",
                  usecols=["model", "T", "vg_nu", "vg_sigma", "vg_theta", "cf_alg_order", "s_analytic",
                           "cgmy_Y", "best_N_tol6"])
_v5 = _v5[_v5["best_N_tol6"] > 0]
_vg = _v5[_v5["model"] == "VG"]
_p = 2 * _vg["T"] / _vg["vg_nu"]
_rel = (_vg["cf_alg_order"] - _p) / _p
chk("X1 VG rows = 28,089", 28089, len(_vg), tol=0, unit="rows")
chk("X1 share cf_alg_order < 2T/nu = 100%", 100.0, float((_vg["cf_alg_order"] < _p).mean() * 100), tol=0.005, unit="%")
chk("X1 |rel gap| median = 2.2%", 2.2, float(_rel.abs().median() * 100), tol=0.05, unit="%")
chk("X1 |rel gap| p90 = 8.3%", 8.3, float(_rel.abs().quantile(0.9) * 100), tol=0.05, unit="%")
chk("X1 |rel gap| max = 28.4%", 28.4, float(_rel.abs().max() * 100), tol=0.05, unit="%")
chk("X1 share gap > 1% = 79.0%", 79.0, float((_rel.abs() > 0.01).mean() * 100), tol=0.05, unit="%")
chk("X1 share gap > 5% = 22.1%", 22.1, float((_rel.abs() > 0.05).mean() * 100), tol=0.05, unit="%")
chk("X1 Spearman = 0.999", 0.999, float(_spr(_vg["cf_alg_order"], _p)[0]), tol=0.0005, unit="")
chk("X1 Pearson = 0.997", 0.997, float(_np.corrcoef(_vg["cf_alg_order"], _p)[0, 1]), tol=0.0005, unit="")
_a = _vg["vg_sigma"] ** 2 * _vg["vg_nu"] / 2
chk("X1 sigma^2 nu u^2/2 at u=40 median = 6.4", 6.4, float((_a * 1600).median()), tol=0.05, unit="")
chk("X1 sigma^2 nu u^2/2 at u=40 min = 0.27", 0.27, float((_a * 1600).min()), tol=0.005, unit="")
def _local(u):
    a = _a.to_numpy(); b = (_vg["vg_theta"].to_numpy() * _vg["vg_nu"].to_numpy()) ** 2
    h = (1 + a * u * u) ** 2 + b * u * u
    dh = 4 * a * u * u * (1 + a * u * u) + 2 * b * u * u
    return 0.5 * (_vg["T"] / _vg["vg_nu"]).to_numpy() * dh / h / _p.to_numpy()
chk("X1 local exponent / (2T/nu) at u=40, median = 0.85", 0.85, float(_np.median(_local(40.0))), tol=0.005, unit="")
chk("X1 local exponent / (2T/nu) at u=40, min = 0.23", 0.23, float(_np.min(_local(40.0))), tol=0.005, unit="")
chk("X1 local exponent / (2T/nu) at u=400, median = 0.998", 0.998, float(_np.median(_local(400.0))), tol=0.0005, unit="")
for _f in ("VG", "NIG"):
    _s = _v5[_v5["model"] == _f]["s_analytic"]
    chk(f"X1 s_analytic on {_f}: one value 0.5", 1, int(_s.nunique()) + int(abs(_s.iloc[0] - 0.5) > 0), tol=0, unit="")
_sc = _v5[_v5["model"] == "CGMY"]["s_analytic"]
chk("X1 s_analytic CGMY distinct = 27,975", 27975, int(_sc.nunique()), tol=0, unit="")
_cg = _v5[_v5["model"] == "CGMY"]
chk("X1 CGMY rows = 27,976", 27976, len(_cg), tol=0, unit="rows")
chk("X1 CGMY Spearman(Y, labelled N) = -0.87", -0.87, float(_spr(_cg["cgmy_Y"], _cg["best_N_tol6"])[0]), tol=0.005, unit="")
chk("X1 CGMY Spearman(s_analytic, labelled N) = +0.87", 0.87, float(_spr(_cg["s_analytic"], _cg["best_N_tol6"])[0]), tol=0.005, unit="")
chk("X1 s_analytic CGMY min = 0.150", 0.150, float(_sc.min()), tol=0.0005, unit="")
chk("X1 s_analytic CGMY max = 0.950", 0.950, float(_sc.max()), tol=0.0005, unit="")

# fresh set F
_fb = pd.read_csv("dataset_fresh_r2_base.csv", usecols=["model"])
_fa = pd.read_csv("dual_oracle_fresh_r2_audit.csv", usecols=["accepted"])
_ff = pd.read_csv("dataset_fresh_r2.csv", usecols=["model", "best_N_tol6"])
chk("X2 F drawn = 14,814", 14814, len(_fb), tol=0, unit="rows")
chk("X2 F accepted = 13,867", 13867, int(_fa["accepted"].sum()), tol=0, unit="rows")
chk("X2 F acceptance = 93.61%", 93.61, float(_fa["accepted"].mean() * 100), tol=0.005, unit="%")
chk("X2 F rows = 13,866", 13866, int((_ff["best_N_tol6"] > 0).sum()), tol=0, unit="rows")
for _f, _n in (("VG", 4639), ("CGMY", 4597), ("NIG", 4630)):
    chk(f"X2 F {_f} rows = {_n}", _n, int((_ff["model"] == _f).sum()), tol=0, unit="rows")

# high-order filters, oracle level (v5)
_ho = pd.read_csv("ml_review2_highorder.csv").set_index(["family", "filter"])
for _f, _r, _m, _md, _s1024, _nm in (("none", 99.73, 149, 96, 98.83, 1.19), ("exp_p6", 99.84, 330, 256, 99.45, 0.31),
                                      ("exp_p8", 99.89, 212, 192, 99.55, 0.40), ("exp_p12", 99.92, 169, 96, 99.56, 0.53),
                                      ("exp_p16", 99.92, 159, 96, 99.55, 0.62)):
    _row = _ho.loc[("all", _f)]
    chk(f"X3 {_f} reachable = {_r}%", _r, float(_row["reachable_pct"]), tol=0.005, unit="%")
    chk(f"X3 {_f} mean first N = {_m}", _m, float(_row["first_N_mean"]), tol=0.5, unit="")
    chk(f"X3 {_f} median first N = {_md}", _md, float(_row["first_N_median"]), tol=0, unit="")
    chk(f"X3 {_f} success at N=1024 = {_s1024}%", _s1024, float(_row["success_at_N1024"]), tol=0.005, unit="%")
    chk(f"X3 {_f} non-monotone = {_nm}%", _nm, float(_row["nonmonotone_pct"]), tol=0.005, unit="%")
chk("X3 oracle best mean N in C2 = 126.6", 126.6, float(_ho.loc[("all", "oracle best in C2"), "first_N_mean"]), tol=0.05, unit="")
chk("X3 oracle best mean N in CH = 121.7", 121.7, float(_ho.loc[("all", "oracle best in CH"), "first_N_mean"]), tol=0.05, unit="")
chk("X3 reproduction of the earlier review cell = 0.00 pp", 0.0,
    float(pd.read_csv("ml_review2_repro.csv")["max_abs_diff_pp"].iloc[0]), tol=1e-9, unit="pp")

# exploratory sweep, C2 / 25 trees (v5)
_sw = pd.read_csv("ml_review2_sweep.csv")
_c = _sw[(_sw["catalogue"] == "C2") & (_sw["trees"] == 25)]
_mc = pd.read_csv("ml_review2_margin_curve.csv")
_mc = _mc[(_mc["catalogue"] == "C2") & (_mc["trees"] == 25) & (_mc["scheme"] == "CAL-F")]
for _f, _x, _q in (("VG", 98.1, 97.8), ("CGMY", 82.5, 81.1), ("NIG", 86.0, 83.0)):
    _g = _c[(_c["scheme"] == "CAL-F") & (_c["held_out"] == _f)]
    chk(f"X4 m=1 held-out success {_f} = {_x}%", _x, float(_g["heldout_m1_success"].mean()), tol=0.05, unit="%")
    chk(f"X4 q90 coverage {_f} = {_q}%", _q, float(_g["heldout_q90_coverage"].mean()), tol=0.05, unit="%")
for _sch, _cal, _fams, _mn, _N in (("CAL-F", 99.68, (99.96, 99.92, 99.98), 99.79, 870),
                                    ("CAL-R", 99.81, (99.72, 97.39, 99.91), 97.34, 548)):
    _g = _c[_c["scheme"] == _sch]
    chk(f"X4 {_sch} calibration success = {_cal}%", _cal, float(_g["cal_success"].mean()), tol=0.005, unit="%")
    for _f, _x in zip(("VG", "CGMY", "NIG"), _fams):
        chk(f"X4 {_sch} held-out {_f} = {_x}%", _x, float(_g[_g["held_out"] == _f]["heldout_success"].mean()), tol=0.005, unit="%")
    chk(f"X4 {_sch} lowest held-out case = {_mn}%", _mn, float(_g["heldout_success"].min()), tol=0.005, unit="%")
    chk(f"X4 {_sch} mean N pooled = {_N}", _N, float(_g["heldout_mean_N"].mean()), tol=1.0, unit="")
_vgm = _mc[_mc["held_out"] == "VG"].groupby("m")["heldout_success"].mean()
geq("X4 VG deployed rule reaches 99.5% at m=1.5", 99.5, float(_vgm.loc[1.5]))
chk("X4 VG deployed rule below 99.5% at m=1.25", 99.26, float(_vgm.loc[1.25]), tol=0.01, unit="%")
for _sch, _share in (("CAL-F", 95.4), ("CAL-R", 98.1)):
    _g = _c[_c["scheme"] == _sch]
    _b = _g["heldout_fail_below_first_success"].sum()
    _t = _b + _g["heldout_fail_at_or_above_first_success"].sum() + _g["heldout_fail_filter_never_reaches_on_grid"].sum()
    chk(f"X4 {_sch} failures below first success = {_share}%", _share, float(_b / _t * 100), tol=0.05, unit="%")
_sel = pd.read_csv("ml_review2_selection.csv").set_index("trees")
for _t, _x in ((25, 82.6), (50, 91.5), (100, 105.5), (200, 137.4)):
    chk(f"X5 selection: estimated batch cost T={_t} = {_x} us", _x, float(_sel.loc[_t, "est_batch_us_per_option"]), tol=0.05, unit="us")
chk("X5 T* = 25", 25, int(_sel[_sel["chosen"]].index[0]), tol=0, unit="")
geq("X5 every T reaches the calibration target in all 18 cases", 1, int(_sel["target_reached_all"].all()), tol=0)

# v5 exploratory cost summary (Sections 2-4) and final F summary (Section 6)
_v5s = pd.read_csv("ml_review2_cost_v5_summary.csv")
_fs = pd.read_csv("ml_review2_cost_final_summary.csv")
def _row(_t, _m, _ho="pooled", _sc="headline"):
    return _t[(_t["method"] == _m) & (_t["held_out"] == _ho) & (_t["scope"] == _sc)].iloc[0]
_L = "learned C2 T=25 CAL-F"
_r = _row(_v5s, _L, _sc="six-seed mean")
chk("X6 v5 learned pooled success = 99.95%", 99.95, float(_r["success"]), tol=0.005, unit="%")
chk("X6 v5 learned stable success = 99.95%", 99.95, float(_r["stable_success"]), tol=0.005, unit="%")
chk("X6 v5 learned failures (mean over seeds) = 40", 40, float(_r["n_fail"]), tol=0.5, unit="")
chk("X6 v5 learned failure error median = 3.4 eps", 3.4, float(_r["fail_err_over_eps_median"]), tol=0.05, unit="eps")
chk("X6 v5 learned largest error over seeds = 7.7e-4", 7.7e-4, float(_r["err_max_over_seeds"]), tol=0.05e-4, unit="")
_r = _row(_v5s, "learned C2 T=25 CAL-R", _sc="six-seed mean")
chk("X6 v5 CAL-R failures = 832", 832, float(_r["n_fail"]), tol=0.5, unit="")
chk("X6 v5 CAL-R largest error over seeds = 7.8e-3", 7.8e-3, float(_r["err_max_over_seeds"]), tol=0.05e-3, unit="")
_r = _row(_v5s, "fixed none, N calibrated on training families", _sc="six-seed mean")
chk("X6 v5 fixed none success = 99.70%", 99.70, float(_r["success"]), tol=0.005, unit="%")
chk("X6 v5 fixed none stable = 99.69%", 99.69, float(_r["stable_success"]), tol=0.005, unit="%")
for _m, _s, _n in (("learned C2 T=50 CAL-F", 99.94, 889), ("learned C2 T=100 CAL-F", 99.94, 893),
                   ("learned C2 T=200 CAL-F", 99.95, 897), ("learned C9 T=25 CAL-F", 99.91, 1495),
                   ("learned C9 T=200 CAL-F", 99.97, 1040), ("learned CH T=25 CAL-F", 99.94, 829)):
    _r = _row(_v5s, _m, _sc="six-seed mean")
    chk(f"X6 v5 {_m} success = {_s}%", _s, float(_r["success"]), tol=0.005, unit="%")
    chk(f"X6 v5 {_m} mean N = {_n}", _n, float(_r["mean_N"]), tol=0.5, unit="")
chk("X6 v5 CH T=25 batch = 108 us", 108, float(_row(_v5s, "learned CH T=25 CAL-F", _sc="six-seed mean")["batch_us"]), tol=0.5, unit="us")
chk("X6 v5 C2 T=25 batch = 99 us", 99, float(_row(_v5s, _L, _sc="six-seed mean")["batch_us"]), tol=0.5, unit="us")
_tm = pd.read_csv("ml_review2_timing.csv")
_pr = _tm[_tm["component"].str.startswith("predict_")]
def _pt(_mode, _comp, _cat, _T):
    return float(_pr[(_pr["mode"] == _mode) & (_pr["component"] == _comp) & (_pr["catalogue"] == _cat) & (_pr["trees"] == _T)]["us"].iloc[0])
for _cat, _T, _s1, _b in (("C2", 25, 257, 7.1), ("C2", 50, 393, 14.2), ("C2", 100, 717, 27.8), ("C2", 200, 1388, 59.4),
                          ("C9", 25, 715, 18.6), ("C9", 200, 5166, 153.0), ("CH", 25, 621, 19.6)):
    chk(f"X6 prediction {_cat} T={_T} one option = {_s1} us", _s1, _pt("single", "predict_tree_", _cat, _T), tol=0.5, unit="us")
    chk(f"X6 prediction {_cat} T={_T} batch = {_b} us", _b, _pt("batch", "predict_tree_", _cat, _T), tol=0.05, unit="us")
chk("X6 estimator.predict C2 T=25 one option = 1,277 us", 1277, _pt("single", "predict_estimator", "C2", 25), tol=0.5, unit="us")
chk("X6 timing run load at start = 45", 45.46, float(_tm["load_start"].iloc[0]), tol=0.01, unit="")
chk("X6 timing run load at end = 23", 23.50, float(_tm["load_end"].iloc[0]), tol=0.01, unit="")

# final assessment on F
_r = _row(_fs, _L)
chk("X7 F learned success = 99.99%", 99.99, float(_r["success"]), tol=0.005, unit="%")
chk("X7 F learned stable = 99.99%", 99.99, float(_r["stable_success"]), tol=0.005, unit="%")
chk("X7 F learned mean N = 880", 880, float(_r["mean_N"]), tol=0.5, unit="")
chk("X7 F learned failures = 2", 2, float(_r["n_fail"]), tol=0, unit="")
chk("X7 F learned largest error = 2.2e-6", 2.2e-6, float(_r["err_max"]), tol=0.05e-6, unit="")
_r6 = _row(_fs, _L, _sc="six-seed mean")
chk("X7 F learned six-seed success = 99.98%", 99.98, float(_r6["success"]), tol=0.005, unit="%")
chk("X7 F learned largest error over seeds = 5.3e-6", 5.3e-6, float(_r6["err_max_over_seeds"]), tol=0.05e-6, unit="")
_fc = pd.read_csv("ml_review2_final.csv")
_fc = _fc[(_fc["catalogue"] == "C2") & (_fc["trees"] == 25) & (_fc["scheme"] == "CAL-F")]
chk("X7 F lowest case = 99.87%", 99.87, float(_fc["heldout_success"].min()), tol=0.005, unit="%")
_lo = _fc.loc[_fc["heldout_success"].idxmin()]
chk("X7 F lowest case is CGMY seed 99 with margin 3", 1, int(_lo["held_out"] == "CGMY" and int(_lo["seed"]) == 99 and _lo["margin"] == 3.0), tol=0, unit="")
chk("X7 F CGMY margin 4 in the other five seeds", 5, int(((_fc["held_out"] == "CGMY") & (_fc["margin"] == 4.0)).sum()), tol=0, unit="")
for _f, _s, _m, _n, _k in (("VG", 99.98, 3, 1426, 1), ("CGMY", 99.98, 4, 856, 1), ("NIG", 100.00, 3, 358, 0)):
    _r = _row(_fs, _L, _f)
    chk(f"X7 F {_f} success = {_s}%", _s, float(_r["success"]), tol=0.005, unit="%")
    chk(f"X7 F {_f} margin = {_m}", _m, float(_r["margin"]), tol=0, unit="")
    chk(f"X7 F {_f} mean N = {_n}", _n, float(_r["mean_N"]), tol=0.5, unit="")
    chk(f"X7 F {_f} failures = {_k}", _k, float(_r["n_fail"]), tol=0, unit="")
for _m, _s, _n, _k, _e in (("fixed none, N calibrated on training families", 99.73, 1536, 37, 2.7e-5),
                           ("fixed exp_p6, N calibrated on training families", 99.44, 1195, 78, 1.8e-4),
                           ("adaptive doubling none, delta=1e-06 [reuse]", 99.91, 375, 13, 5.4e-5),
                           ("adaptive doubling none, delta=1e-07 [reuse]", 100.00, 520, 0, None),
                           ("adaptive doubling exp_p6, delta=1e-06 [reuse]", 99.98, 795, 3, 1.6e-6),
                           ("adaptive doubling exp_p6, delta=1e-07 [reuse]", 100.00, 1152, 0, None)):
    _r = _row(_fs, _m)
    chk(f"X7 F {_m[:34]} success = {_s}%", _s, float(_r["success"]), tol=0.005, unit="%")
    chk(f"X7 F {_m[:34]} mean N = {_n}", _n, float(_r["mean_N"]), tol=0.5, unit="")
    chk(f"X7 F {_m[:34]} failures = {_k}", _k, float(_r["n_fail"]), tol=0, unit="")
    if _e is not None:
        chk(f"X7 F {_m[:34]} largest error = {_e:g}", _e, float(_r["err_max"]), tol=0.05 * 10 ** _np.floor(_np.log10(_e)), unit="")
_mcF = pd.read_csv("ml_review2_final_margin_curve.csv")
_mcF = _mcF[(_mcF["catalogue"] == "C2") & (_mcF["trees"] == 25) & (_mcF["scheme"] == "CAL-F") & (_mcF["m"] == 1.0)]
for _f, _x, _q in (("VG", 98.1, 97.7), ("CGMY", 82.1, 80.5), ("NIG", 86.2, 83.3)):
    chk(f"X7 F m=1 success {_f} = {_x}%", _x, float(_mcF[_mcF["held_out"] == _f]["heldout_success"].mean()), tol=0.05, unit="%")
    chk(f"X7 F q90 coverage {_f} = {_q}%", _q, float(_fc[_fc["held_out"] == _f]["heldout_q90_coverage"].mean()), tol=0.05, unit="%")
for _m, _s, _n in (("learned C2 T=50 CAL-F", 99.95, 889), ("learned C2 T=100 CAL-F", 99.96, 892),
                   ("learned C2 T=200 CAL-F", 100.00, 915), ("learned C2 T=25 CAL-R", 98.62, 512),
                   ("learned C9 T=25 CAL-F", 99.97, 2107), ("learned CH T=25 CAL-F", 99.97, 834)):
    _r = _row(_fs, _m)
    chk(f"X7 F {_m} success = {_s}%", _s, float(_r["success"]), tol=0.005, unit="%")
    chk(f"X7 F {_m} mean N = {_n}", _n, float(_r["mean_N"]), tol=0.5, unit="")
chk("X7 F CAL-R CGMY = 96.78%", 96.78, float(_row(_fs, "learned C2 T=25 CAL-R", "CGMY")["success"]), tol=0.005, unit="%")
chk("X7 F CAL-R largest error 4.8e-3 is on NIG", 4.8e-3, float(_row(_fs, "learned C2 T=25 CAL-R", "NIG")["err_max"]), tol=0.05e-3, unit="")
_c9 = _fc  # placeholder to keep names short
_c9m = pd.read_csv("ml_review2_final.csv")
_c9m = _c9m[(_c9m["catalogue"] == "C9") & (_c9m["trees"] == 25) & (_c9m["scheme"] == "CAL-F") & (_c9m["seed"] == 20260513)]
chk("X7 F C9 T=25 margin 16 for VG and CGMY (headline)", 2, int((_c9m["margin"] == 16.0).sum()), tol=0, unit="")
for _m, _s1, _b in ((_L, 397, 101), ("fixed none, N calibrated on training families", 163, 145),
                    ("fixed exp_p6, N calibrated on training families", 144, 108),
                    ("adaptive doubling none, delta=1e-06 [independent]", 176, 72),
                    ("adaptive doubling none, delta=1e-06 [reuse]", 128, 37),
                    ("adaptive doubling none, delta=1e-07 [independent]", 214, 100),
                    ("adaptive doubling none, delta=1e-07 [reuse]", 149, 52),
                    ("adaptive doubling exp_p6, delta=1e-06 [independent]", 328, 150),
                    ("adaptive doubling exp_p6, delta=1e-06 [reuse]", 244, 77),
                    ("adaptive doubling exp_p6, delta=1e-07 [independent]", 421, 219),
                    ("adaptive doubling exp_p6, delta=1e-07 [reuse]", 302, 111)):
    _r = _row(_fs, _m)
    chk(f"X8 F {_m[:40]} one option = {_s1} us", _s1, float(_r["single_us"]), tol=0.5, unit="us")
    chk(f"X8 F {_m[:40]} batch = {_b} us", _b, float(_r["batch_us"]), tol=0.5, unit="us")
_r = _row(_fs, _L)
chk("X8 F learned feature+COS one option = 139 us", 139, float(_r["single_us_free_prediction"]), tol=0.5, unit="us")
chk("X8 F learned feature+COS batch = 94 us", 94, float(_r["batch_us_free_prediction"]), tol=0.5, unit="us")
_cp = pd.read_csv("ml_review2_comparability.csv")
_cp = _cp[(_cp["scope"] == "headline") & (_cp["held_out"] == "pooled")]
_cb = _cp[_cp["mode"] == "batch"].set_index("baseline")["reduces_cost_at_comparable_reliability"]
_cs = _cp[_cp["mode"] == "single"].set_index("baseline")["reduces_cost_at_comparable_reliability"]
chk("X8 batch: learned reduces cost vs fixed none", 1, int(_cb["fixed none, N calibrated on training families"]), tol=0, unit="")
chk("X8 batch: learned reduces cost vs fixed exp_p6", 1, int(_cb["fixed exp_p6, N calibrated on training families"]), tol=0, unit="")
chk("X8 batch: not vs adaptive none delta=1e-6 reuse", 0, int(_cb["adaptive doubling none, delta=1e-06 [reuse]"]), tol=0, unit="")
chk("X8 batch: not vs adaptive none delta=1e-7 reuse", 0, int(_cb["adaptive doubling none, delta=1e-07 [reuse]"]), tol=0, unit="")
chk("X8 batch: not vs adaptive exp_p6 delta=1e-6 reuse", 0, int(_cb["adaptive doubling exp_p6, delta=1e-06 [reuse]"]), tol=0, unit="")
chk("X8 batch: exp_p6 variants beaten = 3 of 4", 3, int(_cb[[b for b in _cb.index if "exp_p6, delta" in b]].sum()), tol=0, unit="")
chk("X8 single: learned beats only one baseline", 1, int(_cs.sum()), tol=0, unit="")
chk("X8 single: that baseline is adaptive exp_p6 delta=1e-7 independent", 1,
    int(bool(_cs["adaptive doubling exp_p6, delta=1e-07 [independent]"])), tol=0, unit="")
_oc = pd.read_csv("ml_review2_break_even_oneoff.csv").iloc[0]
chk("X9 labels per training option = 11.4 ms", 11.4, float(_oc["label_seconds_per_row"] * 1e3), tol=0.05, unit="ms")
chk("X9 learned one-off = 654 s", 654, float(_oc["learned"]), tol=0.5, unit="s")
chk("X9 labels only (fixed N) = 639 s", 639, float(_oc["fixed"]), tol=0.5, unit="s")
chk("X9 fits + calibration = 15 s", 15.0, float(_oc["learned_fits_and_calibration"]), tol=0.05, unit="s")
_oo = pd.read_csv("ml_review2_oneoff.csv")
_fit = _oo[_oo["component"].str.startswith("forest fit") & _oo["filter"].isin(["none", "exp_p6"]) & (_oo["trees"] == 25)]
chk("X9 fits on both families, 25 trees = 8.3 s", 8.3, float(_fit[_fit["component"] == "forest fit, both"]["seconds"].sum()), tol=0.05, unit="s")
chk("X9 CAL-F inner fits, 25 trees = 6.2 s", 6.2, float(_fit[_fit["component"] == "forest fit, inner"]["seconds"].sum()), tol=0.05, unit="s")
chk("X9 calibration step, 25 trees = 0.5 s", 0.5, float(_oo[_oo["component"].str.startswith("CAL-F") & (_oo["trees"] == 25)]["seconds"].iloc[0]), tol=0.05, unit="s")
_sav = float(_row(_fs, "fixed none, N calibrated on training families")["batch_us"] - _row(_fs, _L)["batch_us"])
chk("X9 batch saving vs fixed none = 45 us", 45, _sav, tol=0.5, unit="us")
chk("X9 incremental break-even vs fixed = 336,000 options", 336000, float(_oc["learned_fits_and_calibration"]) / (_sav * 1e-6), tol=1000, unit="")
chk("X9 full break-even vs fixed = 15 million options", 15e6, float(_oc["learned"]) / (_sav * 1e-6), tol=0.5e6, unit="")
_be = pd.read_csv("ml_review2_break_even.csv")
chk("X9 cheapest comparable baseline: no break-even (both modes, both scopes)", 4, int((_be["break_even_options"] == float("inf")).sum()), tol=0, unit="")
_e2 = pd.read_csv("ml_review2_e2e_final.csv")
chk("X10 e2e quantities within 15% = 44 of 48", 44, int(_e2["within_15pct"].sum()), tol=0, unit="")
chk("X10 e2e quantities = 48", 48, len(_e2), tol=0, unit="")
_e2l = _e2[_e2["method"].str.startswith("learned")].set_index(["held_out", "mode"])["measured_us"]
_e2a = _e2[_e2["method"] == "adaptive doubling none, delta=1e-06 [reuse]"].set_index(["held_out", "mode"])["measured_us"]
for _f, _lb, _ab, _ls, _as in (("VG", 143, 53, 388, 136), ("CGMY", 139, 48, 373, 108), ("NIG", 35, 14, 281, 77)):
    chk(f"X10 e2e {_f} learned batch = {_lb} us", _lb, float(_e2l[(_f, "batch")]), tol=0.5, unit="us")
    chk(f"X10 e2e {_f} adaptive batch = {_ab} us", _ab, float(_e2a[(_f, "batch")]), tol=0.5, unit="us")
    chk(f"X10 e2e {_f} learned one option = {_ls} us", _ls, float(_e2l[(_f, "single")]), tol=0.5, unit="us")
    chk(f"X10 e2e {_f} adaptive one option = {_as} us", _as, float(_e2a[(_f, "single")]), tol=0.5, unit="us")
_cons = open("ml_review2_final_consistency.txt").read()
chk("X10 final calibration curves equal the sweep (3,888 rows, 432 cases)", 1,
    int("rows matched: 3888" in _cons and "cases matched: 432 margins identical: True" in _cons and "CONSISTENCY OK" in _cons), tol=0, unit="")

# fix round 1 (supervisor-judge findings): per-family batch costs, free prediction,
# failure magnitudes, tree-count failures, unreached calibration targets
_cpf = pd.read_csv("ml_review2_comparability.csv")
_cpf = _cpf[(_cpf["scope"] == "headline") & (_cpf["mode"] == "batch")]
for _f, _l, _n, _p6 in (("VG", 143, 138, 93), ("CGMY", 129, 207, 138), ("NIG", 30, 91, 93)):
    _g = _cpf[_cpf["held_out"] == _f].set_index("baseline")
    chk(f"X11 batch {_f} learned = {_l} us", _l, float(_g["learned_us"].iloc[0]), tol=0.5, unit="us")
    chk(f"X11 batch {_f} fixed none = {_n} us", _n, float(_g.loc["fixed none, N calibrated on training families", "baseline_us"]), tol=0.5, unit="us")
    chk(f"X11 batch {_f} fixed exp_p6 = {_p6} us", _p6, float(_g.loc["fixed exp_p6, N calibrated on training families", "baseline_us"]), tol=0.5, unit="us")
chk("X11 batch VG: learned NOT cheaper than fixed none", 0,
    int(_cpf[(_cpf["held_out"] == "VG") & (_cpf["baseline"] == "fixed none, N calibrated on training families")]["learned_cheaper"].iloc[0]), tol=0, unit="")
_fs2 = pd.read_csv("ml_review2_cost_final_summary.csv")
_rr = _fs2[(_fs2["method"] == _L) & (_fs2["held_out"] == "pooled") & (_fs2["scope"] == "headline")].iloc[0]
chk("X11 free prediction one option = 139 us", 139, float(_rr["single_us_free_prediction"]), tol=0.5, unit="us")
chk("X11 free prediction batch = 94 us", 94, float(_rr["batch_us_free_prediction"]), tol=0.5, unit="us")
chk("X11 learned failures within 2.2 eps", 2.2, float(_rr["fail_err_over_eps_max"]), tol=0.05, unit="eps")
for _m, _x in (("fixed none, N calibrated on training families", 27), ("adaptive doubling none, delta=1e-06 [reuse]", 54)):
    _q = _fs2[(_fs2["method"] == _m) & (_fs2["held_out"] == "pooled") & (_fs2["scope"] == "headline")].iloc[0]
    chk(f"X11 {_m[:30]} largest failure = {_x} eps", _x, float(_q["fail_err_over_eps_max"]), tol=0.5, unit="eps")
_q = _fs2[(_fs2["method"] == "fixed exp_p6, N calibrated on training families") & (_fs2["held_out"] == "pooled") & (_fs2["scope"] == "headline")].iloc[0]
chk("X11 fixed exp_p6 failures above 10 eps = 16", 16, float(_q["n_fail_gt_10eps"]), tol=0, unit="")
chk("X11 fixed exp_p6 failures above 100 eps = 1", 1, float(_q["n_fail_gt_100eps"]), tol=0, unit="")
for _t, _k, _e in ((25, 2, 2.2e-6), (50, 7, 1.5e-5), (100, 5, 5.3e-6), (200, 0, None)):
    _q = _fs2[(_fs2["method"] == f"learned C2 T={_t} CAL-F") & (_fs2["held_out"] == "pooled") & (_fs2["scope"] == "headline")].iloc[0]
    chk(f"X11 F T={_t} failures = {_k}", _k, float(_q["n_fail"]), tol=0, unit="")
    if _e is None:
        geq(f"X11 F T={_t} largest error below 1e-6", 0, 1e-6 - float(_q["err_max"]), tol=0)
    else:
        chk(f"X11 F T={_t} largest error = {_e:g}", _e, float(_q["err_max"]), tol=0.05 * 10 ** _np.floor(_np.log10(_e)), unit="")
_v5b = pd.read_csv("ml_review2_cost_v5_summary.csv")
for _m, _k, _e in (("learned C2 T=25 CAL-F", 40, 7.7e-4), ("learned C2 T=50 CAL-F", 49, 7.9e-4), ("learned C2 T=100 CAL-F", 48, 7.7e-4),
                   ("learned C2 T=200 CAL-F", 42, 9.0e-5), ("learned C9 T=25 CAL-F", 75, 1.0e-2), ("learned C9 T=200 CAL-F", 22, 4.5e-3),
                   ("learned CH T=25 CAL-F", 52, 7.7e-4)):
    _q = _v5b[(_v5b["method"] == _m) & (_v5b["held_out"] == "pooled") & (_v5b["scope"] == "six-seed mean")].iloc[0]
    chk(f"X11 v5 {_m} failures = {_k}", _k, float(_q["n_fail"]), tol=0.5, unit="")
    chk(f"X11 v5 {_m} largest error = {_e:g}", _e, float(_q["err_max_over_seeds"]), tol=0.05 * 10 ** _np.floor(_np.log10(_e)), unit="")
_swu = pd.read_csv("ml_review2_sweep.csv")
for _t, _k in ((25, 4), (50, 1)):
    _g = _swu[(_swu["catalogue"] == "C9") & (_swu["trees"] == _t) & (_swu["scheme"] == "CAL-F")]
    chk(f"X11 C9 T={_t} target not reached in {_k} of 18", _k, int((~_g["target_reached"].astype(bool)).sum()), tol=0, unit="")
_hof = pd.read_csv("ml_review2_highorder.csv").set_index(["family", "filter"])
for _f, _x in (("exp_p6", 0.31), ("exp_p8", 0.40), ("exp_p12", 0.53), ("exp_p16", 0.62)):
    chk(f"X11 non-monotone {_f} = {_x}%", _x, float(_hof.loc[("all", _f), "nonmonotone_pct"]), tol=0.005, unit="%")

# fix round 2 (verification panel): ties, end-to-end VG equality, CAL-R margin choice
_ti = pd.read_csv("ml_review2_ties.csv")
chk("X12 ties on F (headline) = 711", 711, int(_ti["ties"].sum()), tol=0, unit="")
chk("X12 ties share = 5.1%", 5.1, float(_ti["ties"].sum() / _ti["rows"].sum() * 100), tol=0.05, unit="%")
chk("X12 tie rule does not change success on any family", 0.0,
    float((_ti["success_ties_to_none"] - _ti["success_ties_to_exp_p6"]).abs().max()), tol=1e-9, unit="pp")
_ffc = pd.read_csv("ml_review2_final.csv")
_ffc = _ffc[(_ffc["catalogue"] == "C2") & (_ffc["trees"] == 25) & (_ffc["scheme"] == "CAL-F") & (_ffc["seed"] == 20260513)].set_index("held_out")
for _f in ("VG", "CGMY", "NIG"):
    chk(f"X12 ties script reproduces the frozen margin {_f}", float(_ffc.loc[_f, "margin"]), float(_ti.set_index("held_out").loc[_f, "margin"]), tol=0, unit="")
    chk(f"X12 ties script reproduces the success {_f}", float(_ffc.loc[_f, "heldout_success"]), float(_ti.set_index("held_out").loc[_f, "success_ties_to_none"]), tol=1e-9, unit="%")
_e3 = pd.read_csv("ml_review2_e2e_final.csv")
_vgb = _e3[(_e3["held_out"] == "VG") & (_e3["mode"] == "batch")].set_index("method")["measured_us"]
chk("X12 e2e VG batch learned = 143 us", 143, float(_vgb["learned C2 T=25 CAL-F"]), tol=0.5, unit="us")
chk("X12 e2e VG batch fixed none = 143 us", 143, float(_vgb["fixed none, N calibrated on training families"]), tol=0.5, unit="us")
chk("X12 e2e mean model/measured = 0.94 (about 6% below)", 0.94, float(_e3["model_over_measured"].mean()), tol=0.005, unit="")
chk("X12 e2e VG single adaptive exp_p6 model low by 30-34%", 0.66, float(_e3[(_e3["held_out"] == "VG") & (_e3["mode"] == "single") & (_e3["method"] == "adaptive doubling exp_p6, delta=1e-06 [independent]")]["model_over_measured"].iloc[0]), tol=0.005, unit="")
_sw5 = pd.read_csv("ml_review2_sweep.csv")
_cr = _sw5[(_sw5["catalogue"] == "C2") & (_sw5["trees"] == 25) & (_sw5["scheme"] == "CAL-R")]
chk("X12 CAL-R margin 2 for held-out CGMY in all seeds", 6, int((_cr[_cr["held_out"] == "CGMY"]["margin"] == 2.0).sum()), tol=0, unit="")
_cf = _sw5[(_sw5["catalogue"] == "C2") & (_sw5["trees"] == 25) & (_sw5["scheme"] == "CAL-F")]
chk("X12 CAL-F CGMY margin 4 in five seeds, 3 in one", 5, int((_cf[_cf["held_out"] == "CGMY"]["margin"] == 4.0).sum()), tol=0, unit="")
chk("X12 CAL-R NIG margin 3 in five seeds, 2 in one", 5, int((_cr[_cr["held_out"] == "NIG"]["margin"] == 3.0).sum()), tol=0, unit="")
_t24 = pd.read_csv("ml_review2_timing.csv")
_c24 = _t24[(_t24["component"] == "cos") & (_t24["mode"] == "single") & (_t24["N"] == 24) & _t24["filter"].isin(["none", "exp_p6"])]["us"]
chk("X12 COS overhead at N=24 between 25 and 33 us (min)", 25.7, float(_c24.min()), tol=0.05, unit="us")
chk("X12 COS overhead at N=24 between 25 and 33 us (max)", 32.9, float(_c24.max()), tol=0.05, unit="us")

# fix round 3 (oracle item 5): float32 convention and the CGMY threshold
_fc5 = pd.read_csv("ml_review2_float_check.csv").set_index(["held_out", "precision"])
_fin5 = pd.read_csv("ml_review2_final.csv")
_fin5 = _fin5[(_fin5["catalogue"] == "C2") & (_fin5["trees"] == 25) & (_fin5["scheme"] == "CAL-F") & (_fin5["seed"] == 20260513)].set_index("held_out")
for _f in ("VG", "CGMY", "NIG"):
    chk(f"X13 float32 check reproduces frozen margin {_f}", float(_fin5.loc[_f, "margin"]), float(_fc5.loc[(_f, "float32"), "margin"]), tol=0, unit="")
    chk(f"X13 float32 check reproduces frozen success {_f}", float(_fin5.loc[_f, "heldout_success"]), float(_fc5.loc[(_f, "float32"), "heldout_success"]), tol=1e-9, unit="%")
chk("X13 CGMY calibration success at m=3 = 99.494%", 99.494, float(_fc5.loc[("CGMY", "float32"), "cal_success_m3"]), tol=0.0005, unit="%")
chk("X13 CGMY m=3 short of target by 4 of 56,158", 4, int(_np.ceil(0.995 * 56158) - round(_fc5.loc[("CGMY", "float32"), "cal_success_m3"] / 100 * 56158)), tol=0, unit="")
chk("X13 float64 CGMY margin = 3", 3, float(_fc5.loc[("CGMY", "float64"), "margin"]), tol=0, unit="")
chk("X13 float64 CGMY success = 99.89%", 99.89, float(_fc5.loc[("CGMY", "float64"), "heldout_success"]), tol=0.005, unit="%")
chk("X13 float64 CGMY failures = 5", 5, float(_fc5.loc[("CGMY", "float64"), "n_fail"]), tol=0, unit="")
chk("X13 float64 CGMY mean N = 785", 785, float(_fc5.loc[("CGMY", "float64"), "mean_N"]), tol=0.5, unit="")
chk("X13 float32 CGMY mean N = 856", 856, float(_fc5.loc[("CGMY", "float32"), "mean_N"]), tol=0.5, unit="")
for _f in ("VG", "NIG"):
    chk(f"X13 float64 {_f} keeps the margin", float(_fc5.loc[(_f, "float32"), "margin"]), float(_fc5.loc[(_f, "float64"), "margin"]), tol=0, unit="")
    chk(f"X13 float64 {_f} keeps the success", float(_fc5.loc[(_f, "float32"), "heldout_success"]), float(_fc5.loc[(_f, "float64"), "heldout_success"]), tol=1e-9, unit="%")
_mcs = pd.read_csv("ml_review2_margin_curve.csv")
_mcs = _mcs[(_mcs["catalogue"] == "C2") & (_mcs["scheme"] == "CAL-F") & (_mcs["held_out"] == "CGMY") & (_mcs["m"] == 3.0)]
geq("X13 CGMY m=3 passes with seed 99 (T=25)", 99.5, float(_mcs[(_mcs["seed"] == 99) & (_mcs["trees"] == 25)]["cal_success"].iloc[0]), tol=0)
geq("X13 CGMY m=3 passes with 50 trees (headline)", 99.5, float(_mcs[(_mcs["seed"] == 20260513) & (_mcs["trees"] == 50)]["cal_success"].iloc[0]), tol=0)
geq("X13 CGMY m=3 passes with 100 trees (headline)", 99.5, float(_mcs[(_mcs["seed"] == 20260513) & (_mcs["trees"] == 100)]["cal_success"].iloc[0]), tol=0)

# X14: second timing run (run B) against the reported run A (review2_timing_robustness.py)
import filecmp as _fcmp
chk("X14 reported timing file is run A (byte for byte)", 1, int(_fcmp.cmp("ml_review2_timing.csv", "ml_review2_timing_runA.csv", shallow=False)), tol=0, unit="")
_tb = pd.read_csv("ml_review2_timing_runB.csv")
chk("X14 run B load at start = 18", 18.0, float(_tb["load_start"].iloc[0]), tol=0.2, unit="")
chk("X14 run B load at end = 20", 20.0, float(_tb["load_end"].iloc[0]), tol=0.35, unit="")
_rs = pd.read_csv("ml_review2_timing_robustness_summary.csv").iloc[0]
chk("X14 one option: run B 1.5% lower (median)", 1.5, float((1 - _rs["median_single_ratio"]) * 100), tol=0.05, unit="%")
chk("X14 batch: run B 0.4% lower (median)", 0.4, float((1 - _rs["median_batch_ratio"]) * 100), tol=0.05, unit="%")
chk("X14 Spearman of the orderings, one option = 0.9997", 0.9997, float(_rs["spearman_single_order"]), tol=0.00005, unit="")
chk("X14 Spearman of the orderings, batch = 0.997", 0.997, float(_rs["spearman_batch_order"]), tol=0.0005, unit="")
_ca = pd.read_csv("ml_review2_comparability.csv"); _cb = pd.read_csv("ml_review2_comparability_runB.csv")
_k = ["scope", "held_out", "mode", "baseline"]
_cm = _ca.merge(_cb, on=_k, suffixes=("_A", "_B"))
chk("X14 comparability rows = 160", 160, len(_cm), tol=0, unit="")
_fl = _cm[_cm["reduces_cost_at_comparable_reliability_A"] != _cm["reduces_cost_at_comparable_reliability_B"]]
chk("X14 verdicts that change = 6", 6, len(_fl), tol=0, unit="")
_gap = _np.maximum((_fl["learned_us_A"] - _fl["baseline_us_A"]).abs() / _fl["baseline_us_A"],
                   (_fl["learned_us_B"] - _fl["baseline_us_B"]).abs() / _fl["baseline_us_B"]) * 100
geq("X14 changed verdicts are near-ties: 6% minus largest gap >= 0", 0.0, 6.0 - float(_gap.max()), tol=0)
_ru = _cm[(_cm["scope"] == "headline") & (_cm["held_out"] == "pooled") & _cm["baseline"].str.startswith("adaptive doubling none") & _cm["baseline"].str.endswith("[reuse]")]
chk("X14 reuse no-filter baselines never flip and never lose", 0, int(_ru["reduces_cost_at_comparable_reliability_A"].sum() + _ru["reduces_cost_at_comparable_reliability_B"].sum()), tol=0, unit="")
_fac = _np.concatenate([_ru["learned_us_A"] / _ru["baseline_us_A"], _ru["learned_us_B"] / _ru["baseline_us_B"]])
chk("X14 learned / adaptive-reuse cost factor min = 1.9", 1.9, float(_fac.min()), tol=0.05, unit="")
chk("X14 learned / adaptive-reuse cost factor max = 3.1", 3.1, float(_fac.max()), tol=0.05, unit="")
_vg = _cm[(_cm["scope"] == "headline") & (_cm["held_out"] == "VG") & (_cm["mode"] == "batch") & (_cm["baseline"] == "fixed none, N calibrated on training families")].iloc[0]
chk("X14 VG batch run B learned = 141 us", 141, float(_vg["learned_us_B"]), tol=0.5, unit="us")
chk("X14 VG batch run B fixed none = 141 us", 141, float(_vg["baseline_us_B"]), tol=0.5, unit="us")
chk("X14 VG batch run A learned = 143 us", 143, float(_vg["learned_us_A"]), tol=0.5, unit="us")
chk("X14 VG batch run A fixed none = 138 us", 138, float(_vg["baseline_us_A"]), tol=0.5, unit="us")
_vp = _cm[(_cm["scope"] == "headline") & (_cm["held_out"] == "pooled") & (_cm["mode"] == "batch") & (_cm["baseline"] == "adaptive doubling none, delta=1e-07 [independent]")].iloc[0]
chk("X14 pooled batch vs independent 1e-7: learned 100 us (run A 100.7 -> 101)", 101, float(_vp["learned_us_A"]), tol=0.5, unit="us")
chk("X14 pooled batch vs independent 1e-7: baseline 100 us", 100, float(_vp["baseline_us_A"]), tol=0.5, unit="us")
_sa = pd.read_csv("ml_review2_cost_final_summary.csv"); _sb = pd.read_csv("ml_review2_cost_final_summary_runB.csv")
_sm = _sa.merge(_sb, on=["method", "held_out", "scope"], suffixes=("_A", "_B"))
_sm = _sm[_sm["scope"] == "headline"]
_sel = _sm[(_sm["method"] == "learned C2 T=25 CAL-F") | ~_sm["method"].str.startswith("learned")]
_dev = _np.abs(_np.concatenate([_sel["single_us_B"] / _sel["single_us_A"], _sel["batch_us_B"] / _sel["batch_us_A"]]) - 1) * 100
geq("X14 frozen rule and baselines: |run B / run A - 1| <= 6% (pooled and per family)", 0.0, 6.0 - float(_dev.max()), tol=0)
_po = _sm[_sm["held_out"] == "pooled"]
_all = _np.abs(_np.concatenate([_po["single_us_B"] / _po["single_us_A"], _po["batch_us_B"] / _po["batch_us_A"]]) - 1) * 100
chk("X14 larger forests move by up to 30% (pooled, any method)", 30, float(_all.max()), tol=0.5, unit="%")
_pf = _cm[(_cm["scope"] == "headline") & (_cm["held_out"] != "pooled") & _cm["baseline"].str.startswith("adaptive doubling none") & _cm["baseline"].str.endswith("[reuse]")]
_pff = _np.concatenate([_pf["learned_us_A"] / _pf["baseline_us_A"], _pf["learned_us_B"] / _pf["baseline_us_B"]])
chk("X14 per-family factor min = 1.75", 1.75, float(_pff.min()), tol=0.005, unit="")
chk("X14 per-family factor max = 3.7", 3.7, float(_pff.max()), tol=0.05, unit="")
import re as _re2
_lw = [float(x) for x in _re2.findall(r"load1=([0-9.]+)", open("review2_load_watch.txt").read())]
chk("X14 load watch readings = 82", 82, len(_lw), tol=0, unit="")
chk("X14 load watch min = 14", 14, min(_lw), tol=0.5, unit="")
chk("X14 load watch max = 48", 48, max(_lw), tol=0.5, unit="")
chk("X14 timed configurations = 34", 34, int(_sa[(_sa["held_out"] == "pooled") & (_sa["scope"] == "headline")]["method"].nunique()), tol=0, unit="")
_mx = 0.0
for (_ho, _sc), _g in _sa.merge(_sb, on=["method", "held_out", "scope"], suffixes=("_A", "_B")).groupby(["held_out", "scope"]):
    _g = _g[(_g["method"] == "learned C2 T=25 CAL-F") | ~_g["method"].str.startswith("learned")]
    for _md in ("single", "batch"):
        _a = _g[f"{_md}_us_A"].to_numpy(); _b = _g[f"{_md}_us_B"].to_numpy()
        for _i in range(len(_a)):
            for _j in range(_i + 1, len(_a)):
                if (_a[_i] - _a[_j]) * (_b[_i] - _b[_j]) < 0:
                    _mx = max(_mx, abs(_a[_i] - _a[_j]) / min(_a[_i], _a[_j]) * 100, abs(_b[_i] - _b[_j]) / min(_b[_i], _b[_j]) * 100)
geq("X14 ordering flips among frozen rule and baselines are within 6% (6 minus largest gap >= 0)", 0.0, 6.0 - _mx, tol=0)

# X15: the planned quiet timing run (run C) against the reported run A
_tc = pd.read_csv("ml_review2_timing_runC.csv")
chk("X15 run C load at start = 1.7 (below the default guard of 2)", 1.7, float(_tc["load_start"].iloc[0]), tol=0.05, unit="")
chk("X15 run C load at end = 3.8", 3.8, float(_tc["load_end"].iloc[0]), tol=0.05, unit="")
_rc = pd.read_csv("ml_review2_timing_robustness_summary_runC.csv").iloc[0]
chk("X15 one option: run C 3.0% lower (median)", 3.0, float((1 - _rc["median_single_ratio"]) * 100), tol=0.05, unit="%")
chk("X15 batch: run C 3.7% lower (median)", 3.7, float((1 - _rc["median_batch_ratio"]) * 100), tol=0.05, unit="%")
chk("X15 Spearman of the orderings, one option = 1.000", 1.000, float(_rc["spearman_single_order"]), tol=0.0005, unit="")
chk("X15 Spearman of the orderings, batch = 0.998", 0.998, float(_rc["spearman_batch_order"]), tol=0.0005, unit="")
_sC = pd.read_csv("ml_review2_cost_final_summary_runC.csv")
_mC = _sa.merge(_sC, on=["method", "held_out", "scope"], suffixes=("_A", "_C"))
_mC = _mC[_mC["scope"] == "headline"]
_selC = _mC[(_mC["method"] == "learned C2 T=25 CAL-F") | ~_mC["method"].str.startswith("learned")]
_devC = _np.abs(_np.concatenate([_selC["single_us_C"] / _selC["single_us_A"], _selC["batch_us_C"] / _selC["batch_us_A"]]) - 1) * 100
geq("X15 frozen rule and baselines: |run C / run A - 1| <= 8%", 0.0, 8.0 - float(_devC.max()), tol=0)
_poC = _mC[_mC["held_out"] == "pooled"]
_allC = _np.abs(_np.concatenate([_poC["single_us_C"] / _poC["single_us_A"], _poC["batch_us_C"] / _poC["batch_us_A"]]) - 1) * 100
geq("X15 larger forests in run C move by less than the 30% of run B", 0.0, 30.0 - float(_allC.max()), tol=0)
_cc = pd.read_csv("ml_review2_comparability_runC.csv")
_cmC = _ca.merge(_cc, on=_k, suffixes=("_A", "_C"))
_flC = _cmC[_cmC["reduces_cost_at_comparable_reliability_A"] != _cmC["reduces_cost_at_comparable_reliability_C"]]
chk("X15 verdicts that change = 3", 3, len(_flC), tol=0, unit="")
_gapC = _np.maximum((_flC["learned_us_A"] - _flC["baseline_us_A"]).abs() / _flC["baseline_us_A"],
                    (_flC["learned_us_C"] - _flC["baseline_us_C"]).abs() / _flC["baseline_us_C"]) * 100
geq("X15 changed verdicts are near-ties (7% minus largest gap >= 0)", 0.0, 7.0 - float(_gapC.max()), tol=0)
_ruC = _cmC[(_cmC["scope"] == "headline") & _cmC["baseline"].str.startswith("adaptive doubling none") & _cmC["baseline"].str.endswith("[reuse]")]
chk("X15 reuse no-filter baselines never lose in run C", 0, int(_ruC["reduces_cost_at_comparable_reliability_C"].sum()), tol=0, unit="")
_fPC = (_ruC["learned_us_C"] / _ruC["baseline_us_C"])[_ruC["held_out"] == "pooled"]
_fFC = (_ruC["learned_us_C"] / _ruC["baseline_us_C"])[_ruC["held_out"] != "pooled"]
geq("X15 pooled factor in run C within 1.9 to 3.1 (lower)", 1.9, float(_fPC.min()), tol=0.005)
geq("X15 pooled factor in run C within 1.9 to 3.1 (upper)", 0.0, 3.1 - float(_fPC.max()), tol=0)
geq("X15 per-family factor in run C within 1.7 to 3.7 (lower)", 1.7, float(_fFC.min()), tol=0.005)
geq("X15 per-family factor in run C within 1.7 to 3.7 (upper)", 0.0, 3.7 - float(_fFC.max()), tol=0)
_vgC = _cmC[(_cmC["scope"] == "headline") & (_cmC["held_out"] == "VG") & (_cmC["mode"] == "batch") & (_cmC["baseline"] == "fixed none, N calibrated on training families")].iloc[0]
chk("X15 VG batch run C learned = 134 us", 134, float(_vgC["learned_us_C"]), tol=0.5, unit="us")
chk("X15 VG batch run C fixed none = 133 us", 133, float(_vgC["baseline_us_C"]), tol=0.5, unit="us")
_mxC = 0.0
for (_ho, _sc), _g in _sa.merge(_sC, on=["method", "held_out", "scope"], suffixes=("_A", "_C")).groupby(["held_out", "scope"]):
    _g = _g[(_g["method"] == "learned C2 T=25 CAL-F") | ~_g["method"].str.startswith("learned")]
    for _md in ("single", "batch"):
        _a = _g[f"{_md}_us_A"].to_numpy(); _c = _g[f"{_md}_us_C"].to_numpy()
        for _i in range(len(_a)):
            for _j in range(_i + 1, len(_a)):
                if (_a[_i] - _a[_j]) * (_c[_i] - _c[_j]) < 0:
                    _mxC = max(_mxC, abs(_a[_i] - _a[_j]) / min(_a[_i], _a[_j]) * 100, abs(_c[_i] - _c[_j]) / min(_c[_i], _c[_j]) * 100)
geq("X15 ordering flips among frozen rule and baselines within 7% (7 minus largest gap >= 0)", 0.0, 7.0 - _mxC, tol=0)

print("=" * 90)
print(f"SUMMARY: {CHECKS - len(FAILS)}/{CHECKS} checks passed.")
if FAILS:
    print("FAILED CHECKS:")
    for f in FAILS:
        print(f"   - {f}")
    sys.exit(1)
print("ALL HEADLINE NUMBERS VERIFIED AGAINST RAW CSVs.")
sys.exit(0)
