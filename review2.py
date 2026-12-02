"""Experiments of the second supervisor review (protocol_review2.md).

Revised learned rule R(C, T, m): features cf_alg_order, moneyness, T (no
s_analytic); one log-N random forest per filter on that filter's own first
successful N; the 0.90 quantile over the first T trees; the filter with the
smallest predicted N; a multiplicative margin m and rounding up to the
16-point N grid. Every price is read from a twelve-filter price grid
(price_grid_r2.py), because every rule returns N on that grid.

Subcommands
  features   cf_alg_order against 2T/nu on VG, and the values of s_analytic.
  highorder  Oracle-level comparison of exponential filters p = 6, 8, 12, 16
             and no filter (first successful N, reachability, stability).
  repro      Reproduces one cell of the earlier review (planned features with
             s_analytic, nine filters, 200 trees, N rounded up to the
             labelling grid, seed 20260513) from the price grid.
  sweep      Exploratory v5 sweep: six seeds x three held-out families x
             catalogues {C2, C9, CH} x T {25, 50, 100, 200} x schemes
             {CAL-F, CAL-R} x margins. Writes ml_review2_sweep.csv,
             ml_review2_margin_curve.csv, ml_review2_choices.csv and a
             per-row cache in review2_cache/.
  baselines  Fixed-N (calibrated on the training families) and adaptive
             doubling on each held-out v5 family, from the price grid.
  summary    Pools the sweep over seeds and families.

All v5 results are exploratory (v5 has been examined during development).
Run: .venv/bin/python -u review2.py <subcommand> [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from build_dataset import N_GRID

BASE = os.path.dirname(os.path.abspath(__file__))
CSV_V5 = os.path.join(BASE, "dataset_pathA_v5_dual_oracle.csv")
GRID_V5 = os.path.join(BASE, "price_grid_v5_r2.npz")
CACHE = os.path.join(BASE, "review2_cache")

TOL = 1e-6
SEEDS = [20260513, 7, 101, 2027, 31337, 99]
FAMS = ("VG", "CGMY", "NIG")
FEATS = ["cf_alg_order", "moneyness", "T"]
FEATS_PLANNED = ["cf_alg_order", "moneyness", "T", "s_analytic"]
Q = 0.90
TREES = (25, 50, 100, 200)
MARGINS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 16.0)
TARGET = 0.995
G = np.array(list(N_GRID) + [2048, 3072, 4096])
N_LAB = np.array(N_GRID)
CATALOGUES = {
    "C2": ["none", "exp_p6"],
    "C9": ["none", "fejer", "lanczos", "raised_cos", "exp_p2", "exp_p4", "exp_p6",
           "vandeven_p4", "erfclog_p4"],
    "CH": ["none", "exp_p6", "exp_p8", "exp_p12", "exp_p16"],
}
N_JOBS = 8
ADAPT_SEQ = [32, 64, 128, 256, 512, 1024, 2048, 4096]


# ----------------------------------------------------------------------------
# data: dataset rows + twelve-filter price grid
# ----------------------------------------------------------------------------

class Data:
    """Rows, features and every success/error lookup the rules need."""

    def __init__(self, df: pd.DataFrame, grid_path: str):
        z = np.load(grid_path, allow_pickle=True)
        ref = df["ref_price"].to_numpy()
        assert len(z["ref_price"]) == len(df), "price grid does not match the dataset"
        assert np.array_equal(z["ref_price"], ref), "price grid reference differs"
        assert list(z["n_grid"]) == list(G)
        self.df = df
        self.model = df["model"].to_numpy().astype(str)
        self.filters = [str(f) for f in z["filters"]]
        self.fidx = {f: i for i, f in enumerate(self.filters)}
        with np.errstate(invalid="ignore"):
            err = np.abs(z["prices"] - ref[:, None, None])
        err[~np.isfinite(err)] = np.inf
        self.err = err                                   # (n, 12, 16)
        self.ok = err < TOL
        n_lab = len(N_LAB)
        lab_ok = self.ok[:, :, :n_lab]
        idx = np.where(lab_ok.any(-1), lab_ok.argmax(-1), -1)
        self.first_lab = np.where(idx >= 0, N_LAB[np.maximum(idx, 0)], -1)   # (n, 12) N or -1
        idx16 = np.where(self.ok.any(-1), self.ok.argmax(-1), -1)
        self.first16_j = idx16                                               # (n, 12) index or -1
        # stable[r, f, j]: success at grid j and at every larger grid point
        self.stable = np.flip(np.logical_and.accumulate(np.flip(self.ok, -1), axis=-1), -1)
        for f in ("none", "exp_p6"):
            if f"{f}_N" in df.columns:
                assert np.array_equal(self.first_lab[:, self.fidx[f]], df[f"{f}_N"].to_numpy())

    def X(self, rows, feats=FEATS):
        return self.df[feats].to_numpy()[rows]


def load_v5() -> Data:
    df = pd.read_csv(CSV_V5)
    df = df[df["best_N_tol6"] > 0].reset_index(drop=True)
    return Data(df, GRID_V5)


# ----------------------------------------------------------------------------
# the rule
# ----------------------------------------------------------------------------

def fit_forest(X, logN, seed):
    reg = RandomForestRegressor(n_estimators=200, n_jobs=N_JOBS, random_state=seed)
    reg.fit(X, logN)
    return reg


def per_tree_quantiles(reg, X, trees=TREES, q=Q):
    """{T: predicted N} from the 0.90 quantile of the first T trees (log scale)."""
    tp = np.stack([t.predict(X).astype(np.float32) for t in reg.estimators_])
    return {T: np.exp(np.quantile(tp[:T], q, axis=0)) for T in trees}


def fit_predict(data: Data, fit_rows, eval_sets: dict, seed, filters, feats=FEATS):
    """For each filter: fit on fit_rows (reachable only), predict every eval set.

    Returns {filter: {eval_name: {T: Nhat}}}; filters with < 100 reachable
    training rows are absent, as in the thesis rule."""
    Xf = data.X(fit_rows, feats)
    out = {}
    for f in filters:
        y = data.first_lab[fit_rows, data.fidx[f]]
        m = y > 0
        if m.sum() < 100:
            continue
        reg = fit_forest(Xf[m], np.log(y[m].astype(float)), seed)
        out[f] = {name: per_tree_quantiles(reg, data.X(rows, feats)) for name, rows in eval_sets.items()}
        del reg
    return out


def decide(preds: dict, catalogue, eval_name, T):
    """Filter with the smallest predicted N. Exact ties go to the first filter
    of the catalogue (for C2: none before exp_p6)."""
    names = [f for f in catalogue if f in preds]
    mat = np.stack([preds[f][eval_name][T] for f in names])
    k = np.argmin(mat, axis=0)
    return np.array(names)[k], mat[k, np.arange(mat.shape[1])]


def ceil_grid_index(x):
    """Index in G of the smallest grid value >= x (4096 if x > 4096)."""
    return np.minimum(np.searchsorted(G, np.asarray(x), side="left"), len(G) - 1)


def success(data: Data, rows, fnames, j):
    fi = np.array([data.fidx[f] for f in fnames])
    return data.ok[rows, fi, j]


def calibrate(data: Data, rows, fnames, nhat, margins=MARGINS, target=TARGET):
    """Smallest margin whose success rate on `rows` reaches the target.
    Returns (m*, reached, {m: success rate})."""
    curve = {m: float(success(data, rows, fnames, ceil_grid_index(m * nhat)).mean()) for m in margins}
    for m in margins:
        if curve[m] >= target:
            return m, True, curve
    return margins[-1], False, curve


def metrics(data: Data, rows, fnames, j, nhat=None) -> dict:
    """Accuracy metrics of a rule that prices rows with (filter, G[j])."""
    fi = np.array([data.fidx[f] for f in fnames])
    err = data.err[rows, fi, j]
    hit = err < TOL
    stab = data.stable[rows, fi, j]
    N = G[j]
    miss = ~hit
    out = {
        "n": int(len(rows)), "success": float(hit.mean() * 100),
        "stable_success": float(stab.mean() * 100),
        "mean_N": float(N.mean()), "median_N": float(np.median(N)),
        "err_p99": float(np.quantile(err, 0.99)), "err_p999": float(np.quantile(err, 0.999)),
        "err_max": float(err.max()), "n_fail": int(miss.sum()),
    }
    if miss.any():
        ratio = err[miss] / TOL
        f16 = data.first16_j[rows, fi][miss]
        reach = f16 >= 0
        steps = (f16[reach] - j[miss][reach])
        out.update({
            "fail_err_over_eps_median": float(np.median(ratio)),
            "fail_err_over_eps_p90": float(np.quantile(ratio, 0.9)),
            "fail_err_over_eps_max": float(ratio.max()),
            "fail_share_gt_10eps": float((ratio > 10).mean() * 100),
            "fail_share_gt_100eps": float((ratio > 100).mean() * 100),
            "fail_below_first_success": int((steps > 0).sum()),
            "fail_at_or_above_first_success": int((steps <= 0).sum()),
            "fail_filter_never_reaches_on_grid": int((~reach).sum()),
            "fail_steps_short_median": float(np.median(steps[steps > 0])) if (steps > 0).any() else 0.0,
            "fail_steps_short_max": int(steps[steps > 0].max()) if (steps > 0).any() else 0,
        })
    else:
        out.update({k: 0.0 for k in ("fail_err_over_eps_median", "fail_err_over_eps_p90",
                                     "fail_err_over_eps_max", "fail_share_gt_10eps",
                                     "fail_share_gt_100eps")})
        out.update({"fail_below_first_success": 0, "fail_at_or_above_first_success": 0,
                    "fail_filter_never_reaches_on_grid": 0, "fail_steps_short_median": 0.0,
                    "fail_steps_short_max": 0})
    if nhat is not None:
        fl = data.first_lab[rows, fi]
        out["q90_coverage"] = float(((fl > 0) & (nhat >= fl)).mean() * 100)
    vc = pd.Series(fnames).value_counts(normalize=True)
    out["filter_shares"] = json.dumps({k: round(float(v) * 100, 3) for k, v in vc.items()})
    return out


# ----------------------------------------------------------------------------
# features: cf_alg_order vs 2T/nu, s_analytic values
# ----------------------------------------------------------------------------

def cmd_features(data: Data):
    from scipy.stats import spearmanr
    df = data.df
    vg = df[df["model"] == "VG"]
    p = 2.0 * vg["T"] / vg["vg_nu"]
    est = vg["cf_alg_order"]
    rel = (est - p) / p
    a40 = vg["vg_sigma"] ** 2 * vg["vg_nu"] / 2.0 * 40.0 ** 2
    rows = [
        ("VG rows", len(vg)),
        ("spearman(cf_alg_order, 2T/nu)", float(spearmanr(est, p)[0])),
        ("pearson(cf_alg_order, 2T/nu)", float(np.corrcoef(est, p)[0, 1])),
        ("abs diff median", float((est - p).abs().median())),
        ("abs diff p90", float((est - p).abs().quantile(0.9))),
        ("abs diff max", float((est - p).abs().max())),
        ("rel diff median |.|", float(rel.abs().median())),
        ("rel diff p90 |.|", float(rel.abs().quantile(0.9))),
        ("rel diff max |.|", float(rel.abs().max())),
        ("rel diff mean (signed)", float(rel.mean())),
        ("share estimate below 2T/nu", float((est < p).mean())),
        ("share |rel diff| > 1%", float((rel.abs() > 0.01).mean())),
        ("share |rel diff| > 5%", float((rel.abs() > 0.05).mean())),
        ("sigma^2 nu u^2/2 at u=40: min", float(a40.min())),
        ("sigma^2 nu u^2/2 at u=40: median", float(a40.median())),
        ("corr(rel diff, sigma^2 nu/2) spearman", float(spearmanr(rel, a40)[0])),
    ]
    # exact local slope of the VG modulus at the band ends
    # |phi(u)| = ((1 + a u^2)^2 + (theta nu u)^2)^(-T/(2 nu)), a = sigma^2 nu / 2
    a = vg["vg_sigma"].to_numpy() ** 2 * vg["vg_nu"].to_numpy() / 2.0
    b = (vg["vg_theta"].to_numpy() * vg["vg_nu"].to_numpy()) ** 2
    Tn = vg["T"].to_numpy() / vg["vg_nu"].to_numpy()

    def local(u):
        h = (1 + a * u * u) ** 2 + b * u * u
        dh = 4 * a * u * u * (1 + a * u * u) + 2 * b * u * u      # u dh/du
        return 0.5 * Tn * dh / h                                    # -d log|phi| / d log u

    loc40, loc400 = local(40.0), local(400.0)
    rows += [("local exponent at u=40 / (2T/nu): median", float(np.median(loc40 / p))),
             ("local exponent at u=400 / (2T/nu): median", float(np.median(loc400 / p))),
             ("local exponent at u=40 / (2T/nu): min", float(np.min(loc40 / p)))]
    s = df.groupby("model")["s_analytic"].agg(["min", "max", "nunique"])
    for fam in FAMS:
        rows.append((f"s_analytic {fam} min/max/distinct",
                     f"{s.loc[fam, 'min']:.6g}/{s.loc[fam, 'max']:.6g}/{int(s.loc[fam, 'nunique'])}"))
    cg = df[df["model"] == "CGMY"]
    rows.append(("s_analytic CGMY max |s - (2-Y)/2|",
                 float((cg["s_analytic"] - (2 - cg["cgmy_Y"]) / 2).abs().max())))
    out = pd.DataFrame(rows, columns=["quantity", "value"])
    out.to_csv(os.path.join(BASE, "ml_review2_features.csv"), index=False)
    print(out.to_string(index=False))


# ----------------------------------------------------------------------------
# highorder: oracle-level filter comparison
# ----------------------------------------------------------------------------

def cmd_highorder(data: Data):
    fl = ["none", "exp_p6", "exp_p8", "exp_p12", "exp_p16"]
    rows = []
    for fam in FAMS + ("all",):
        r = np.arange(len(data.df)) if fam == "all" else np.flatnonzero(data.model == fam)
        p6 = data.first_lab[r, data.fidx["exp_p6"]]
        for f in fl:
            i = data.fidx[f]
            fn = data.first_lab[r, i]
            reach = fn > 0
            st_j = np.where(data.stable[r, i, :len(N_LAB)].any(-1),
                            data.stable[r, i, :len(N_LAB)].argmax(-1), -1)
            st = np.where(st_j >= 0, N_LAB[np.maximum(st_j, 0)], -1)
            both = reach & (p6 > 0)
            rec = {"family": fam, "filter": f, "rows": len(r),
                   "reachable_pct": float(reach.mean() * 100),
                   "first_N_mean": float(fn[reach].mean()),
                   "first_N_median": float(np.median(fn[reach])),
                   "nonmonotone_pct": float((reach & (st != fn)).sum() / max(1, reach.sum()) * 100),
                   "smaller_N_than_exp_p6_pct": float((fn[both] < p6[both]).mean() * 100),
                   "larger_N_than_exp_p6_pct": float((fn[both] > p6[both]).mean() * 100)}
            for N in (128, 256, 512, 1024, 4096):
                rec[f"success_at_N{N}"] = float(data.ok[r, i, int(np.flatnonzero(G == N)[0])].mean() * 100)
            rows.append(rec)
        # oracle best N inside each catalogue
        for cat in ("C2", "CH", "C9"):
            fis = [data.fidx[f] for f in CATALOGUES[cat]]
            fn = data.first_lab[r][:, fis].astype(float)
            fn[fn < 0] = np.inf
            best = fn.min(1)
            rows.append({"family": fam, "filter": f"oracle best in {cat}", "rows": len(r),
                         "reachable_pct": float(np.isfinite(best).mean() * 100),
                         "first_N_mean": float(best[np.isfinite(best)].mean()),
                         "first_N_median": float(np.median(best[np.isfinite(best)]))})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(BASE, "ml_review2_highorder.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(out.round(2).to_string(index=False))


# ----------------------------------------------------------------------------
# repro: one cell of the earlier review from the price grid
# ----------------------------------------------------------------------------

def cmd_repro(data: Data):
    """Planned features (with s_analytic), C9, 200 trees, the earlier
    'N rounded up to the labelling grid' variant, seed 20260513.
    Committed values (ml_review_ablations.csv): VG 78.29, CGMY 83.01, NIG 52.79."""
    from cos_filters import cos_put_price
    from pathA_evaluate import make_chf_cum
    seed = 20260513
    ab = pd.read_csv(os.path.join(BASE, "ml_review_ablations.csv"))
    want = ab[(ab["variant"] == "N_rounded_up_to_grid") & (ab["seed"] == seed)].iloc[0]
    res = {}
    for ho in FAMS:
        tr = np.flatnonzero(data.model != ho)
        te = np.flatnonzero(data.model == ho)
        preds = fit_predict(data, tr, {"te": te}, seed, CATALOGUES["C9"], feats=FEATS_PLANNED)
        fnames, nhat = decide(preds, CATALOGUES["C9"], "te", 200)
        yN = np.clip(nhat.round().astype(int), 8, 4096)          # earlier decide()
        pos = np.searchsorted(N_LAB, yN, side="left")
        yN = np.where(pos < len(N_LAB), N_LAB[np.minimum(pos, len(N_LAB) - 1)], yN)
        on = np.isin(yN, G)
        j = np.searchsorted(G, yN)
        hit = np.zeros(len(te), bool)
        hit[on] = success(data, te[on], fnames[on], j[on])
        for k in np.flatnonzero(~on):                              # off-grid N: price directly
            row = data.df.iloc[te[k]]
            chf, cum = make_chf_cum(row)
            p = cos_put_price(chf=chf, cumulants=cum, S0=float(row["S0"]), K=float(row["K"]),
                              T=float(row["T"]), r=float(row["r"]), N=int(yN[k]), L=10.0,
                              filter_name=str(fnames[k]))
            hit[k] = abs(p - float(row["ref_price"])) < TOL
        res[ho] = hit.mean() * 100
        print(f"{ho}: {res[ho]:.2f} (committed {want[ho]:.2f}); off-grid rows priced directly: {(~on).sum()}",
              flush=True)
    worst = max(abs(res[f] - want[f]) for f in FAMS)
    print(f"max |difference| = {worst:.4f} pp")
    pd.DataFrame([{**{f: res[f] for f in FAMS}, "max_abs_diff_pp": worst}]).to_csv(
        os.path.join(BASE, "ml_review2_repro.csv"), index=False)
    return worst


# ----------------------------------------------------------------------------
# sweep: the exploratory v5 grid of configurations
# ----------------------------------------------------------------------------

def run_case(data: Data, seed: int, ho: str, filters_all, feats=FEATS):
    """All fits and predictions for one (seed, held-out family) case."""
    A, B = [f for f in FAMS if f != ho]
    rA = np.flatnonzero(data.model == A)
    rB = np.flatnonzero(data.model == B)
    rAB = np.flatnonzero(data.model != ho)
    rH = np.flatnonzero(data.model == ho)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(rAB)
    cut = int(0.8 * len(perm))
    r_fit, r_cal = np.sort(perm[:cut]), np.sort(perm[cut:])
    preds = {
        "inner_A": fit_predict(data, rA, {"cal": rB}, seed, filters_all, feats),   # fit A -> score B
        "inner_B": fit_predict(data, rB, {"cal": rA}, seed, filters_all, feats),   # fit B -> score A
        "deploy_F": fit_predict(data, rAB, {"H": rH}, seed, filters_all, feats),
        "calR": fit_predict(data, r_fit, {"cal": r_cal, "H": rH}, seed, filters_all, feats),
    }
    return {"A": A, "B": B, "rA": rA, "rB": rB, "rAB": rAB, "rH": rH, "r_cal": r_cal}, preds


def evaluate_case(data: Data, seed, ho, rows, preds, catalogues=CATALOGUES):
    recs, curves, choices, cache = [], [], [], {}
    for cname, cat in catalogues.items():
        for T in TREES:
            for scheme in ("CAL-F", "CAL-R"):
                if scheme == "CAL-F":
                    fa, na = decide(preds["inner_A"], cat, "cal", T)     # scores B rows
                    fb, nb = decide(preds["inner_B"], cat, "cal", T)     # scores A rows
                    cal_rows = np.concatenate([rows["rB"], rows["rA"]])
                    cal_f, cal_n = np.concatenate([fa, fb]), np.concatenate([na, nb])
                    fh, nh = decide(preds["deploy_F"], cat, "H", T)
                else:
                    cal_rows = rows["r_cal"]
                    cal_f, cal_n = decide(preds["calR"], cat, "cal", T)
                    fh, nh = decide(preds["calR"], cat, "H", T)
                m_star, reached, curve = calibrate(data, cal_rows, cal_f, cal_n)
                j_cal = ceil_grid_index(m_star * cal_n)
                j_h = ceil_grid_index(m_star * nh)
                j_h1 = ceil_grid_index(nh)
                key = dict(seed=seed, held_out=ho, catalogue=cname, trees=T, scheme=scheme)
                cal_m = metrics(data, cal_rows, cal_f, j_cal, cal_n)
                h_m = metrics(data, rows["rH"], fh, j_h, nh)
                h_1 = metrics(data, rows["rH"], fh, j_h1, nh)
                recs.append({**key, "margin": m_star, "target_reached": reached,
                             **{f"cal_{k}": v for k, v in cal_m.items()},
                             **{f"heldout_{k}": v for k, v in h_m.items()},
                             "heldout_m1_success": h_1["success"], "heldout_m1_mean_N": h_1["mean_N"]})
                h_curve = {m: float(success(data, rows["rH"], fh, ceil_grid_index(m * nh)).mean())
                           for m in MARGINS}
                for m in MARGINS:
                    curves.append({**key, "m": m, "cal_success": curve[m] * 100,
                                   "heldout_success": h_curve[m] * 100})
                for part, ff, jj in (("cal", cal_f, j_cal), ("heldout", fh, j_h)):
                    vc = pd.DataFrame({"f": ff, "N": G[jj]}).value_counts().reset_index(name="count")
                    for r_ in vc.itertuples():
                        choices.append({**key, "part": part, "filter": r_.f, "N": int(r_.N),
                                        "count": int(r_.count)})
                cache[f"{cname}|{T}|{scheme}|f"] = np.array([data.fidx[f] for f in fh], np.int8)
                cache[f"{cname}|{T}|{scheme}|j"] = j_h.astype(np.int8)
                cache[f"{cname}|{T}|{scheme}|nhat"] = nh.astype(np.float32)
    cache["rows_H"] = rows["rH"]
    return recs, curves, choices, cache


def cmd_sweep(data: Data, seeds=SEEDS, smoke=False):
    os.makedirs(CACHE, exist_ok=True)
    tag = "_smoke" if smoke else ""
    paths = {k: os.path.join(BASE if not smoke else CACHE, f"ml_review2_{k}{tag}.csv")
             for k in ("sweep", "margin_curve", "choices")}
    done = set()
    acc = {k: [] for k in paths}
    if os.path.exists(paths["sweep"]):
        for k, p in paths.items():
            acc[k] = pd.read_csv(p).to_dict("records")
        done = {(int(r["seed"]), r["held_out"]) for r in acc["sweep"]}
    filters_all = sorted({f for c in CATALOGUES.values() for f in c}, key=data.filters.index)
    for seed in seeds:
        for ho in FAMS:
            if (seed, ho) in done:
                continue
            t0 = time.time()
            rows, preds = run_case(data, seed, ho, filters_all)
            t_fit = time.time() - t0
            recs, curves, choices, cache = evaluate_case(data, seed, ho, rows, preds)
            np.savez_compressed(os.path.join(CACHE, f"heldout{tag}_{seed}_{ho}.npz"), **cache)
            for r_ in recs:
                r_["case_seconds"] = t_fit
            acc["sweep"] += recs
            acc["margin_curve"] += curves
            acc["choices"] += choices
            for k in ("margin_curve", "choices", "sweep"):
                pd.DataFrame(acc[k]).to_csv(paths[k], index=False)
            main = [r_ for r_ in recs if r_["catalogue"] == "C2" and r_["scheme"] == "CAL-F"]
            print(f"seed {seed} held-out {ho} ({time.time() - t0:.0f}s): " + "; ".join(
                f"T={r_['trees']} m={r_['margin']} cal {r_['cal_success']:.2f} "
                f"held-out {r_['heldout_success']:.2f} N {r_['heldout_mean_N']:.0f}" for r_ in main),
                flush=True)


# ----------------------------------------------------------------------------
# baselines: fixed N calibrated on training families, adaptive doubling
# ----------------------------------------------------------------------------

def adaptive(data: Data, rows, f, delta):
    """Doubling 32..4096 with filter f; stop at the first k >= 1 with
    |P(N_k) - P(N_{k-1})| < delta; reference used only for scoring."""
    js =[int(np.flatnonzero(G == n)[0]) for n in ADAPT_SEQ]
    P = data.prices[rows][:, data.fidx[f]][:, js]
    stop = np.full(len(rows), len(js) - 1)
    for k in range(len(js) - 1, 0, -1):
        with np.errstate(invalid="ignore"):
            conv = np.abs(P[:, k] - P[:, k - 1]) < delta
        stop = np.where(conv, k, stop)
    return np.array(js)[stop], stop


def cmd_baselines(data: Data):
    out, curve = [], []
    for ho in FAMS:
        tr = np.flatnonzero(data.model != ho)
        te = np.flatnonzero(data.model == ho)
        for f in ("none", "exp_p6"):
            i = data.fidx[f]
            succ_tr = data.ok[tr, i, :].mean(0)
            reach = np.flatnonzero(succ_tr >= TARGET)
            j_fix = int(reach[0]) if len(reach) else len(G) - 1
            fn = np.full(len(te), f)
            m = metrics(data, te, fn, np.full(len(te), j_fix))
            out.append({"held_out": ho, "method": f"fixed {f}, N calibrated on training families",
                        "N_fix": int(G[j_fix]), "train_success": float(succ_tr[j_fix] * 100),
                        "target_reached": bool(len(reach)), **m})
            for jj, N in enumerate(G):
                curve.append({"held_out": ho, "filter": f, "N": int(N),
                              "train_success": float(succ_tr[jj] * 100),
                              "heldout_success": float(data.ok[te, i, jj].mean() * 100)})
            for delta in (1e-6, 1e-7):
                j_ad, stop = adaptive(data, te, f, delta)
                m = metrics(data, te, fn, j_ad)
                out.append({"held_out": ho, "method": f"adaptive doubling {f}, delta={delta:g}",
                            "N_fix": np.nan, "train_success": np.nan,
                            "mean_levels": float(stop.mean() + 1), **m})
    pd.DataFrame(out).to_csv(os.path.join(BASE, "ml_review2_baselines.csv"), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(BASE, "ml_review2_fixed_curve.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pd.DataFrame(out)[["held_out", "method", "N_fix", "success", "stable_success",
                                 "mean_N", "err_p999", "err_max", "n_fail"]].round(4).to_string(index=False))


# ----------------------------------------------------------------------------
# summary: pool the sweep over seeds and families
# ----------------------------------------------------------------------------

def cmd_summary():
    sw = pd.read_csv(os.path.join(BASE, "ml_review2_sweep.csv"))
    keys = ["catalogue", "trees", "scheme"]
    agg = sw.groupby(keys).agg(
        cases=("seed", "size"), margin_median=("margin", "median"),
        margin_min=("margin", "min"), margin_max=("margin", "max"),
        target_reached_all=("target_reached", "all"),
        cal_success_mean=("cal_success", "mean"), cal_mean_N=("cal_mean_N", "mean"),
        heldout_success_mean=("heldout_success", "mean"),
        heldout_success_min=("heldout_success", "min"),
        heldout_stable_mean=("heldout_stable_success", "mean"),
        heldout_mean_N=("heldout_mean_N", "mean"),
        heldout_err_p999_max=("heldout_err_p999", "max"),
        heldout_err_max=("heldout_err_max", "max"),
        heldout_m1_success_mean=("heldout_m1_success", "mean"),
    ).reset_index()
    per_fam = sw.pivot_table(index=keys, columns="held_out", values="heldout_success",
                             aggfunc="mean").reset_index()
    agg = agg.merge(per_fam, on=keys)
    agg.to_csv(os.path.join(BASE, "ml_review2_sweep_summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(agg.round(3).to_string(index=False))


def cmd_recheck(data: Data, prefix="heldout", sweep_csv="ml_review2_sweep.csv"):
    """Recompute every held-out metric of the sweep from the per-row cache
    (filter and grid index of each priced row) and compare with the CSV. The
    column fail_steps_short_max is rewritten with the corrected definition
    (largest shortfall among failures below the first success)."""
    path = os.path.join(BASE, sweep_csv)
    sw = pd.read_csv(path)
    worst, fixed = {}, 0
    for (seed, ho), g in sw.groupby(["seed", "held_out"]):
        z = np.load(os.path.join(CACHE, f"{prefix}_{seed}_{ho}.npz"))
        rows = z["rows_H"]
        for idx, r in g.iterrows():
            key = f"{r['catalogue']}|{int(r['trees'])}|{r['scheme']}"
            fn = np.array(data.filters)[z[key + "|f"].astype(int)]
            m = metrics(data, rows, fn, z[key + "|j"].astype(int), z[key + "|nhat"].astype(np.float64))
            for k, v in m.items():
                if k == "filter_shares":
                    continue
                col = f"heldout_{k}"
                if k == "fail_steps_short_max":
                    if sw.at[idx, col] != v:
                        fixed += 1
                    sw.at[idx, col] = v
                    continue
                d = abs(float(sw.at[idx, col]) - float(v))
                worst[col] = max(worst.get(col, 0.0), d)
    sw.to_csv(path, index=False)
    for k, v in sorted(worst.items()):
        print(f"  {k:45s} max |csv - recomputed| = {v:.3g}")
    print(f"fail_steps_short_max rewritten on {fixed} rows")
    bad = {k: v for k, v in worst.items() if v > 1e-9 and k != "heldout_q90_coverage"}
    assert not bad, f"recomputed metrics differ: {bad}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "highorder", "repro", "sweep", "baselines", "summary",
                                    "recheck"])
    ap.add_argument("--smoke", action="store_true", help="1 seed, 2,000 rows per family")
    args = ap.parse_args()
    t0 = time.time()
    if args.cmd == "summary":
        cmd_summary()
        return 0
    data = load_v5()
    z = np.load(GRID_V5, allow_pickle=True)
    data.prices = z["prices"]
    if args.smoke:
        keep = np.concatenate([np.flatnonzero(data.model == f)[:2000] for f in FAMS])
        df = data.df.iloc[keep].reset_index(drop=True)
        sub = Data.__new__(Data)
        sub.__dict__.update(data.__dict__)
        sub.df, sub.model = df, data.model[keep]
        for k in ("err", "ok", "first_lab", "first16_j", "stable", "prices"):
            setattr(sub, k, getattr(data, k)[keep])
        data = sub
    print(f"Loaded {len(data.df)} rows; {args.cmd}", flush=True)
    if args.cmd == "features":
        cmd_features(data)
    elif args.cmd == "highorder":
        cmd_highorder(data)
    elif args.cmd == "repro":
        cmd_repro(data)
    elif args.cmd == "sweep":
        cmd_sweep(data, seeds=SEEDS[:1] if args.smoke else SEEDS, smoke=args.smoke)
    elif args.cmd == "baselines":
        cmd_baselines(data)
    elif args.cmd == "recheck":
        cmd_recheck(data)
    print(f"Done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
