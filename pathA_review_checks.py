"""Checks requested by the supervisor review of October 2026 (H1' rule, v5 data).

Every check uses the full v5 dual-oracle dataset, the H1' rule of
pathA_h1prime.py (one log-N random forest per filter, trained on that filter's
own first-success column, per-tree quantile, minimum-N decision) and the six
repo seeds. The results are written to ml_review_*.csv and summarised in
Section 4.13 of the thesis.

Subcommands (each writes its own CSV, so they can be run separately):

  lofo      Six-seed LOFO of the H1' rule with per-row predictions saved.
            For every quantile q in Q_GRID the decision is re-derived from the
            same forests, so the q = 0.90 column reproduces ml_pathA_h1prime.csv.
            Writes the failure taxonomy (why each miss happened), the coverage
            of the per-tree quantile on the held-out family, and the
            distribution of the selected filters.
  validate  Coverage of the per-tree quantile on validation data that never
            touches the held-out family: (a) a random 20% of the two training
            families, (b) the other training family (inner leave-one-family-out).
            Headline seed only.
  ablate    Six-seed LOFO for the variants: no s_analytic; filter catalogue
            restricted to {none, exp_p6}; catalogue {none} only; labels replaced
            by the stable threshold (see `nonmono`); predicted N rounded up to
            the labelling grid.
  nonmono   Non-monotonicity of the pricing error in N: how often a filter
            meets the tolerance at one grid N and fails at a larger one, and
            the gap between the first successful N and the stable threshold.
  costs     Accuracy and execution time of fixed-N rules, the adaptive
            doubling procedure and the learned rule (timing of the feature
            fit, the forest prediction and the COS evaluation).
  meixner   Re-scores the 445 eligible Meixner puts of pathA_meixner_probe.py
            (saved in ml_pathA_meixner_probe.csv, same reference prices) with
            the rule fitted on all of v5 with and without s_analytic, and with
            the fixed-N and adaptive-doubling rules.

Needs price_grid_v5.npz (price_grid.py, about 20 s).
Run: .venv/bin/python -u pathA_review_checks.py {lofo,validate,ablate,nonmono,costs}
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from build_dataset import FILTERS, N_GRID
from cos_filters import cos_put_price
from pathA_E1_smoothness import alg_order, row_chf
from pathA_evaluate import make_chf_cum

BASE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(BASE, "dataset_pathA_v5_dual_oracle.csv")
GRID = os.path.join(BASE, "price_grid_v5.npz")
TOL = 1e-6
SEEDS = [20260513, 7, 101, 2027, 31337, 99]
FEATS = ["cf_alg_order", "moneyness", "T", "s_analytic"]
Q_HEAD = 0.90
Q_GRID = [0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99]
FAMS = ("VG", "CGMY", "NIG")
N_JOBS = 8


# ----------------------------------------------------------------------------
# data and price grid
# ----------------------------------------------------------------------------

def load():
    df = pd.read_csv(CSV)
    df = df[df["best_N_tol6"] > 0].reset_index(drop=True)
    z = np.load(GRID, allow_pickle=True)
    assert len(z["ref_price"]) == len(df), "price grid does not match the dataset"
    assert np.allclose(z["ref_price"], df["ref_price"].to_numpy(), rtol=0, atol=0)
    grid = {"prices": z["prices"], "filters": [str(f) for f in z["filters"]],
            "n_ext": [int(n) for n in z["n_grid"]], "n_lab": [int(n) for n in z["n_label_grid"]]}
    err = np.abs(grid["prices"] - df["ref_price"].to_numpy()[:, None, None])
    grid["ok"] = np.isfinite(err) & (err < TOL)
    grid["stable_N"] = stable_threshold(grid["ok"], grid["n_lab"], grid["n_ext"])
    return df, grid


def stable_threshold(ok, n_lab, n_ext):
    """Smallest labelling-grid N from which the error stays below TOL at every
    larger N of the extended grid (up to 4096). -1 if there is none."""
    n_rows, n_f, _ = ok.shape
    # suffix_all[..., j] = ok at every grid point >= j
    suffix_all = np.flip(np.logical_and.accumulate(np.flip(ok, -1), axis=-1), -1)
    lab = suffix_all[:, :, : len(n_lab)]
    idx = np.where(lab.any(-1), lab.argmax(-1), -1)
    return np.where(idx >= 0, np.asarray(n_lab)[np.maximum(idx, 0)], -1)


# ----------------------------------------------------------------------------
# the H1' rule, parametrised
# ----------------------------------------------------------------------------

def fit_rule(df_tr, seed, feats=FEATS, filters=None, targets=None):
    """One log-N forest per filter on that filter's own target column.

    `targets` maps filter -> target array aligned with df_tr (default: the
    first-success column `<filter>_N`). Same settings as pathA_h1prime.py."""
    Xtr = df_tr[feats].to_numpy()
    regs = {}
    for f in (filters or FILTERS):
        yN = (targets[f] if targets is not None else df_tr[f"{f}_N"].to_numpy()).astype(float)
        mask = yN > 0
        if mask.sum() < 100:
            continue
        reg = RandomForestRegressor(n_estimators=200, n_jobs=N_JOBS, random_state=seed)
        reg.fit(Xtr[mask], np.log(yN[mask]))
        regs[f] = reg
    return regs


def tree_quantiles(regs, X, qs):
    """{q: (filters, matrix n_filters x n)} of per-tree quantiles of predicted N."""
    names = list(regs)
    out = {q: [] for q in qs}
    for f in names:
        tp = np.stack([t.predict(X).astype(np.float32) for t in regs[f].estimators_])
        qv = np.quantile(tp, qs, axis=0)
        for i, q in enumerate(qs):
            out[q].append(np.exp(qv[i]))
    return names, {q: np.stack(v) for q, v in out.items()}


def decide(names, mat):
    n = mat.shape[1]
    idx = np.argmin(mat, axis=0)
    yfp = np.array([names[i] for i in idx])
    yNp = np.clip(mat[idx, np.arange(n)].round().astype(int), 8, 4096)
    return yfp, yNp


# ----------------------------------------------------------------------------
# re-pricing at an arbitrary (filter, N), exactly as pathA_evaluate.eval_method
# ----------------------------------------------------------------------------

_DF = None


def _init(df):
    global _DF
    _DF = df


def _price_err(task):
    i, f, N = task
    row = _DF.iloc[i]
    chf, cum = make_chf_cum(row)
    try:
        p = cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]), K=float(row["K"]),
                          T=float(row["T"]), r=float(row["r"]), N=int(max(8, N)), L=10.0,
                          filter_name=str(f))
        return abs(p - float(row["ref_price"]))
    except Exception:
        return float("inf")


def price_errors(pool, rows, yf, yN):
    """Absolute pricing error for each (row, filter, N); duplicates priced once."""
    keys = list(zip(rows.tolist(), yf.tolist(), yN.astype(int).tolist()))
    uniq = list(dict.fromkeys(keys))
    errs = pool.map(_price_err, uniq, chunksize=512)
    lut = dict(zip(uniq, errs))
    return np.array([lut[k] for k in keys])


# ----------------------------------------------------------------------------
# lofo: six seeds, per-row predictions, failure taxonomy, coverage, selections
# ----------------------------------------------------------------------------

def cmd_lofo(df, grid, pool):
    fidx = {f: i for i, f in enumerate(grid["filters"])}
    first = df[[f"{f}_N" for f in grid["filters"]]].to_numpy()
    rows_out, tax, cov, sel = [], [], [], []
    for seed in SEEDS:
        for ho in FAMS:
            t0 = time.time()
            tr = df[df["model"] != ho]
            te_idx = np.flatnonzero(df["model"].to_numpy() == ho)
            te = df.iloc[te_idx]
            regs = fit_rule(tr, seed)
            names, mats = tree_quantiles(regs, te[FEATS].to_numpy(), Q_GRID)
            for q in Q_GRID:
                yfp, yNp = decide(names, mats[q])
                err = price_errors(pool, te_idx, yfp, yNp)
                hit = err < TOL
                ci = np.array([fidx[f] for f in yfp])
                fN = first[te_idx, ci]
                sN = grid["stable_N"][te_idx, ci]
                # coverage of the quantile, per filter, on rows where the filter is reachable
                fcov = []
                for k, f in enumerate(names):
                    lab = first[te_idx, fidx[f]]
                    m = lab > 0
                    fcov.append(float((mats[q][k][m] >= lab[m]).mean()) if m.any() else np.nan)
                cov.append({"seed": seed, "fold": ho, "q": q,
                            "within_tol": hit.mean() * 100,
                            "mean_N": float(yNp.mean()),
                            "decision_coverage": float(((fN > 0) & (yNp >= fN)).mean() * 100),
                            "mean_filter_coverage": float(np.nanmean(fcov) * 100)})
                if q != Q_HEAD:
                    continue
                miss = ~hit
                tax.append({
                    "seed": seed, "fold": ho, "n": len(te_idx), "n_miss": int(miss.sum()),
                    "miss_filter_unreachable": int((miss & (fN <= 0)).sum()),
                    "miss_N_below_first": int((miss & (fN > 0) & (yNp < fN)).sum()),
                    "miss_N_at_or_above_first": int((miss & (fN > 0) & (yNp >= fN)).sum()),
                    "hit_N_below_first": int((hit & (fN > 0) & (yNp < fN)).sum()),
                    "median_ratio_pred_over_first_miss":
                        float(np.median(yNp[miss & (fN > 0)] / fN[miss & (fN > 0)]))
                        if (miss & (fN > 0)).any() else np.nan,
                    "median_ratio_pred_over_first_hit":
                        float(np.median(yNp[hit & (fN > 0)] / fN[hit & (fN > 0)])),
                })
                vc = pd.Series(yfp).value_counts(normalize=True)
                for f, s in vc.items():
                    sel.append({"seed": seed, "fold": ho, "filter": f, "share": s * 100})
                rows_out.append(pd.DataFrame({
                    "seed": seed, "fold": ho, "row": te_idx, "pred_filter": yfp,
                    "pred_N": yNp, "first_N_chosen": fN, "stable_N_chosen": sN,
                    "err": err, "hit": hit}))
            head = [c for c in cov if c["seed"] == seed and c["fold"] == ho and c["q"] == Q_HEAD][0]
            print(f"seed {seed} fold {ho}: within-tol {head['within_tol']:.2f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(cov).to_csv(os.path.join(BASE, "ml_review_quantile_test.csv"), index=False)

    pd.concat(rows_out).to_csv(os.path.join(BASE, "ml_review_h1p_rows.csv.gz"), index=False)
    pd.DataFrame(tax).to_csv(os.path.join(BASE, "ml_review_failure_taxonomy.csv"), index=False)
    pd.DataFrame(cov).to_csv(os.path.join(BASE, "ml_review_quantile_test.csv"), index=False)
    pd.DataFrame(sel).to_csv(os.path.join(BASE, "ml_review_selection_dist.csv"), index=False)

    # consistency with the committed H1' run
    if not os.path.exists(os.path.join(BASE, "ml_pathA_h1prime.csv")):
        return
    ref = pd.read_csv(os.path.join(BASE, "ml_pathA_h1prime.csv"))
    c = pd.DataFrame(cov)
    c = c[c["q"] == Q_HEAD].pivot(index="seed", columns="fold", values="within_tol")
    worst = max(abs(c.loc[s, f] - ref.set_index("seed").loc[s, f]) for s in SEEDS for f in FAMS)
    print(f"max |difference| to ml_pathA_h1prime.csv: {worst:.4f} pp")


# ----------------------------------------------------------------------------
# validate: coverage of the quantile on validation data
# ----------------------------------------------------------------------------

def coverage_rows(df_val, regs, grid_first_cols, pool, idx_val, label):
    names, mats = tree_quantiles(regs, df_val[FEATS].to_numpy(), Q_GRID)
    out = []
    for q in Q_GRID:
        yfp, yNp = decide(names, mats[q])
        err = price_errors(pool, idx_val, yfp, yNp)
        fN = np.array([df_val[f"{f}_N"].to_numpy()[i] for i, f in enumerate(yfp)])
        fcov = []
        for k, f in enumerate(names):
            lab = df_val[f"{f}_N"].to_numpy()
            m = lab > 0
            fcov.append(float((mats[q][k][m] >= lab[m]).mean()) if m.any() else np.nan)
        out.append({**label, "q": q, "n": len(idx_val),
                    "within_tol": float((err < TOL).mean() * 100),
                    "mean_N": float(yNp.mean()),
                    "decision_coverage": float(((fN > 0) & (yNp >= fN)).mean() * 100),
                    "mean_filter_coverage": float(np.nanmean(fcov) * 100)})
    return out


def cmd_validate(df, grid, pool):
    seed = SEEDS[0]
    rng = np.random.default_rng(seed)
    out = []
    for ho in FAMS:
        tr_fams = [f for f in FAMS if f != ho]
        tr_idx = np.flatnonzero(df["model"].to_numpy() != ho)
        # (a) random 80/20 split of the two training families
        perm = rng.permutation(tr_idx)
        cut = int(0.8 * len(perm))
        fit_idx, val_idx = np.sort(perm[:cut]), np.sort(perm[cut:])
        regs = fit_rule(df.iloc[fit_idx], seed)
        out += coverage_rows(df.iloc[val_idx], regs, None, pool, val_idx,
                             {"outer_fold": ho, "validation": "random 20% of training families",
                              "val_family": "+".join(tr_fams)})
        # (b) inner leave-one-family-out inside the training families
        for vf in tr_fams:
            fit_idx = np.flatnonzero(df["model"].to_numpy() == [f for f in tr_fams if f != vf][0])
            val_idx = np.flatnonzero(df["model"].to_numpy() == vf)
            regs = fit_rule(df.iloc[fit_idx], seed)
            out += coverage_rows(df.iloc[val_idx], regs, None, pool, val_idx,
                                 {"outer_fold": ho, "validation": "inner leave-one-family-out",
                                  "val_family": vf})
        print(f"validate fold {ho} done", flush=True)
        pd.DataFrame(out).to_csv(os.path.join(BASE, "ml_review_quantile_val.csv"), index=False)


# ----------------------------------------------------------------------------
# ablate: variants of the H1' rule, six seeds
# ----------------------------------------------------------------------------

def cmd_ablate(df, grid, pool, only=None):
    fl = grid["filters"]
    stable = {f: grid["stable_N"][:, i] for i, f in enumerate(fl)}
    n_lab = np.asarray(grid["n_lab"])
    variants = {
        "base": dict(),
        "no_s_analytic": dict(feats=["cf_alg_order", "moneyness", "T"]),
        "catalogue_none_exp_p6": dict(filters=["none", "exp_p6"]),
        "catalogue_none_only": dict(filters=["none"]),
        "stable_labels": dict(stable=True),
        "N_rounded_up_to_grid": dict(round_up=True),
    }
    if only:
        variants = {k: v for k, v in variants.items() if k in only}
    path = os.path.join(BASE, "ml_review_ablations.csv")
    res = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["variant"], int(r["seed"])) for r in res}
    for name, v in variants.items():
        feats = v.get("feats", FEATS)
        for seed in SEEDS:
            if (name, seed) in done:
                continue
            rec = {"variant": name, "seed": seed}
            for ho in FAMS:
                tr_mask = df["model"].to_numpy() != ho
                te_idx = np.flatnonzero(~tr_mask)
                targets = None
                if v.get("stable"):
                    targets = {f: stable[f][tr_mask] for f in fl}
                regs = fit_rule(df[tr_mask], seed, feats=feats,
                                filters=v.get("filters"), targets=targets)
                names, mats = tree_quantiles(regs, df.iloc[te_idx][feats].to_numpy(), [Q_HEAD])
                yfp, yNp = decide(names, mats[Q_HEAD])
                if v.get("round_up"):
                    pos = np.searchsorted(n_lab, yNp, side="left")
                    yNp = np.where(pos < len(n_lab), n_lab[np.minimum(pos, len(n_lab) - 1)], yNp)
                err = price_errors(pool, te_idx, yfp, yNp)
                rec[ho] = float((err < TOL).mean() * 100)
                rec[f"{ho}_mean_N"] = float(yNp.mean())
            rec["mean"] = float(np.mean([rec[f] for f in FAMS]))
            res.append(rec)
            print(f"{name:24s} seed {seed:>9}: VG {rec['VG']:.2f} CGMY {rec['CGMY']:.2f} "
                  f"NIG {rec['NIG']:.2f} mean {rec['mean']:.2f}", flush=True)
            pd.DataFrame(res).to_csv(path, index=False)


# ----------------------------------------------------------------------------
# nonmono: error non-monotone in N
# ----------------------------------------------------------------------------

def cmd_nonmono(df, grid, pool):
    ok, fl, n_lab, n_ext = grid["ok"], grid["filters"], grid["n_lab"], grid["n_ext"]
    first = df[[f"{f}_N" for f in fl]].to_numpy()
    stab = grid["stable_N"]
    model = df["model"].to_numpy()
    winner = np.array([fl.index(f) for f in df["best_filter_tol6"]])
    r = np.arange(len(df))
    out = []

    def summarise(sel_rows, sel_f, fam, filt):
        fN, sN = first[sel_rows, sel_f], stab[sel_rows, sel_f]
        m = fN > 0
        diff = m & (sN != fN)
        out.append({
            "family": fam, "filter": filt, "reachable": int(m.sum()),
            "nonmonotone": int(diff.sum()),
            "nonmonotone_pct": float(diff.sum() / max(1, m.sum()) * 100),
            "no_stable_threshold_up_to_4096": int((m & (sN < 0)).sum()),
            "median_stable_over_first": float(np.median(sN[diff & (sN > 0)] / fN[diff & (sN > 0)]))
            if (diff & (sN > 0)).any() else np.nan,
        })

    for fam in FAMS + ("all",):
        rows = r if fam == "all" else np.flatnonzero(model == fam)
        for i, f in enumerate(fl):
            summarise(rows, np.full(len(rows), i), fam, f)
        summarise(rows, winner[rows], fam, "label-optimal filter")
    pd.DataFrame(out).to_csv(os.path.join(BASE, "ml_review_nonmono.csv"), index=False)

    # label change if the stable threshold replaced the first success
    best_stable_N = np.where(stab > 0, stab, 10 ** 9).min(1)
    best_stable_f = np.array(fl)[np.where(stab > 0, stab, 10 ** 9).argmin(1)]
    chg_N = (best_stable_N != df["best_N_tol6"].to_numpy())
    chg_f = (best_stable_f != df["best_filter_tol6"].to_numpy())
    print(f"Rows whose optimal (filter, N) label changes under the stable threshold: "
          f"N {chg_N.mean() * 100:.2f}%, filter {chg_f.mean() * 100:.2f}%")
    pd.DataFrame([{"rows": len(df), "label_N_changes": int(chg_N.sum()),
                   "label_filter_changes": int(chg_f.sum())}]).to_csv(
        os.path.join(BASE, "ml_review_nonmono_labels.csv"), index=False)
    print(pd.DataFrame(out).query("filter in ['none','exp_p6','label-optimal filter']").to_string())


# ----------------------------------------------------------------------------
# costs: accuracy and time of simple alternatives vs the learned rule
# ----------------------------------------------------------------------------

def _time(fn, reps):
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def timing_table(df, n_rows=300, seed=0):
    """Median single-thread wall time (microseconds) of each component."""
    rng = np.random.default_rng(seed)
    sample = df.iloc[rng.choice(len(df), n_rows, replace=False)]
    n_ext = sorted(set(N_GRID) | {2048, 3072, 4096})
    rec = []
    for f in ("none", "exp_p6"):
        for N in n_ext:
            ts = []
            for _, row in sample.iterrows():
                chf, cum = make_chf_cum(row)
                ts.append(_time(lambda: cos_put_price(
                    chf=chf, cumulants=cum, S0=float(row["S0"]), K=float(row["K"]),
                    T=float(row["T"]), r=float(row["r"]), N=N, L=10.0, filter_name=f), 3))
            rec.append({"component": f"COS price ({f})", "N": N, "median_us": np.median(ts) * 1e6})
    ts = [_time(lambda: alg_order(row_chf(row)), 3) for _, row in sample.iterrows()]
    rec.append({"component": "feature cf_alg_order", "N": np.nan, "median_us": np.median(ts) * 1e6})
    return pd.DataFrame(rec)


def cmd_costs(df, grid, pool):
    fl, n_ext = grid["filters"], grid["n_ext"]
    ok, prices = grid["ok"], grid["prices"]
    model = df["model"].to_numpy()
    tt = timing_table(df)
    t_cos = {(r.component.split("(")[1][:-1], int(r.N)): r.median_us
             for r in tt.itertuples() if r.component.startswith("COS")}
    t_feat = float(tt.loc[tt.component == "feature cf_alg_order", "median_us"].iloc[0])

    # forest prediction time of the H1' rule: one batch of 10,000 and single rows
    seed = SEEDS[0]
    tr = df[df["model"] != "VG"]
    te = df[df["model"] == "VG"]
    regs = fit_rule(tr, seed)
    for reg in regs.values():
        reg.set_params(n_jobs=1)
    Xb = te[FEATS].to_numpy()[:10000]
    t_batch = _time(lambda: tree_quantiles(regs, Xb, [Q_HEAD]), 1) / len(Xb) * 1e6
    t_single = np.median([_time(lambda: tree_quantiles(regs, Xb[i:i + 1], [Q_HEAD]), 1)
                          for i in range(50)]) * 1e6
    tt = pd.concat([tt, pd.DataFrame([
        {"component": "H1' forest prediction, batch of 10,000 (per option)", "N": np.nan,
         "median_us": t_batch},
        {"component": "H1' forest prediction, single option", "N": np.nan,
         "median_us": t_single}])])
    tt.to_csv(os.path.join(BASE, "ml_review_timing.csv"), index=False)
    print(tt.to_string())

    out = []

    def add(method, fam, hit, n_used, time_us):
        out.append({"method": method, "family": fam, "within_tol": float(np.mean(hit) * 100),
                    "mean_N": float(np.mean(n_used)), "mean_time_us": float(np.mean(time_us))})

    fams = {f: model == f for f in FAMS}
    fams["all"] = np.ones(len(df), bool)
    # fixed (filter, N)
    for f in ("none", "exp_p6"):
        i = fl.index(f)
        for j, N in enumerate(n_ext):
            for fam, m in fams.items():
                add(f"fixed {f}, N={N}", fam, ok[m, i, j], np.full(m.sum(), N),
                    np.full(m.sum(), t_cos[(f, N)]))
    # adaptive doubling: N = 32, 64, ...; stop when two successive prices
    # differ by less than tol_stop; at most N = 4096
    seq = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    js = [n_ext.index(n) for n in seq]
    for f in ("none", "exp_p6"):
        i = fl.index(f)
        P = prices[:, i, js]
        for tol_stop in (1e-6, 1e-7):
            stop = np.full(len(df), len(seq) - 1)
            for k in range(len(seq) - 1, 0, -1):
                conv = np.abs(P[:, k] - P[:, k - 1]) < tol_stop
                stop = np.where(conv, k, stop)
            final_N = np.array(seq)[stop]
            hit = ok[np.arange(len(df)), i, np.array(js)[stop]]
            cum_t = np.cumsum([t_cos[(f, n)] for n in seq])
            spent = cum_t[stop]
            for fam, m in fams.items():
                add(f"adaptive doubling {f}, stop |dP|<{tol_stop:g}", fam, hit[m], final_N[m], spent[m])

    # learned rule (from the lofo run) and the oracle
    rows = pd.read_csv(os.path.join(BASE, "ml_review_h1p_rows.csv.gz"))
    for fam in FAMS + ("all",):
        g = rows if fam == "all" else rows[rows["fold"] == fam]
        tN = np.array([t_cos.get((f if f in ("none", "exp_p6") else "exp_p6", n), np.nan)
                       for f, n in zip(g["pred_filter"], _round_to_timed(g["pred_N"]))])
        add("H1' learned (6 seeds), batch prediction", fam, g["hit"], g["pred_N"],
            t_feat + t_batch + tN)
        add("H1' learned (6 seeds), single option", fam, g["hit"], g["pred_N"],
            t_feat + t_single + tN)
    wi = np.array([fl.index(f) for f in df["best_filter_tol6"]])
    bN = df["best_N_tol6"].to_numpy()
    tO = np.array([t_cos[("none" if fl[i] == "none" else "exp_p6", n)] for i, n in zip(wi, bN)])
    for fam, m in fams.items():
        add("oracle first-success (filter, N), not available in practice", fam,
            np.ones(m.sum(), bool), bN[m], tO[m])
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(BASE, "ml_review_costs.csv"), index=False)
    show = res[~res["method"].str.startswith("fixed") |
               res["method"].isin(["fixed none, N=256", "fixed none, N=1024", "fixed none, N=4096",
                                   "fixed exp_p6, N=1024", "fixed exp_p6, N=4096"])]
    print(show.pivot_table(index="method", columns="family", values="within_tol").round(2).to_string())


def cmd_meixner(df, grid, pool):
    import pathA_meixner_probe as M
    mx = pd.read_csv(os.path.join(BASE, "ml_pathA_meixner_probe.csv"))
    ref = mx["ref_fourier_price"].to_numpy()

    def errs(filters, Ns):
        return np.array([abs(M.price_at(mx.iloc[i], f, n) - ref[i])
                         for i, (f, n) in enumerate(zip(filters, Ns))])

    out = []
    for name, feats in (("H1' rule, planned features", FEATS),
                        ("H1' rule without s_analytic", ["cf_alg_order", "moneyness", "T"])):
        regs = fit_rule(df, M.FIT_SEED, feats=feats)
        names, mats = tree_quantiles(regs, mx[feats].to_numpy(), [Q_HEAD])
        yfp, yNp = decide(names, mats[Q_HEAD])
        out.append({"method": name, "within_tol": float((errs(yfp, yNp) < TOL).mean() * 100),
                    "mean_N": float(yNp.mean())})
    for f in ("none", "exp_p6"):
        for N in (256, 512, 1024, 1536):
            out.append({"method": f"fixed {f}, N={N}",
                        "within_tol": float((errs([f] * len(mx), [N] * len(mx)) < TOL).mean() * 100),
                        "mean_N": float(N)})
    seq = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    for f in ("none", "exp_p6"):
        P = np.array([[M.price_at(mx.iloc[i], f, n) for n in seq] for i in range(len(mx))])
        stop = np.full(len(mx), len(seq) - 1)
        for k in range(len(seq) - 1, 0, -1):
            stop = np.where(np.abs(P[:, k] - P[:, k - 1]) < TOL, k, stop)
        fin = P[np.arange(len(mx)), stop]
        out.append({"method": f"adaptive doubling {f}, stop |dP|<1e-06",
                    "within_tol": float((np.abs(fin - ref) < TOL).mean() * 100),
                    "mean_N": float(np.array(seq)[stop].mean())})
    res = pd.DataFrame(out)
    res.insert(0, "n", len(mx))
    res.to_csv(os.path.join(BASE, "ml_review_meixner.csv"), index=False)
    print(res.round(2).to_string())


def _round_to_timed(N):
    """Map an arbitrary N to the nearest timed grid point at or above it."""
    timed = np.array(sorted(set(N_GRID) | {2048, 3072, 4096}))
    pos = np.searchsorted(timed, np.asarray(N), side="left")
    return timed[np.minimum(pos, len(timed) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lofo", "validate", "ablate", "nonmono", "costs", "meixner"])
    ap.add_argument("--only", nargs="*", help="ablate: run only these variants")
    ap.add_argument("--smoke", action="store_true",
                    help="one seed, 1,500 rows per family, outputs to the scratch prefix")
    args = ap.parse_args()
    t0 = time.time()
    df, grid = load()
    if args.smoke:
        global SEEDS, BASE
        SEEDS = SEEDS[:1]
        BASE = os.environ.get("REVIEW_SMOKE_DIR", "/tmp")
        keep = np.concatenate([np.flatnonzero(df["model"].to_numpy() == f)[:1500] for f in FAMS])
        df = df.iloc[keep].reset_index(drop=True)
        grid = {**grid, "prices": grid["prices"][keep], "ok": grid["ok"][keep],
                "stable_N": grid["stable_N"][keep]}
    print(f"Loaded {len(df)} rows; command {args.cmd}", flush=True)
    with Pool(N_JOBS, initializer=_init, initargs=(df,)) as pool:
        if args.cmd == "lofo":
            cmd_lofo(df, grid, pool)
        elif args.cmd == "validate":
            cmd_validate(df, grid, pool)
        elif args.cmd == "ablate":
            cmd_ablate(df, grid, pool, args.only)
        elif args.cmd == "nonmono":
            cmd_nonmono(df, grid, pool)
        elif args.cmd == "costs":
            cmd_costs(df, grid, pool)
        elif args.cmd == "meixner":
            cmd_meixner(df, grid, pool)
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
