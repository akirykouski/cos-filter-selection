"""Cost tables, the choice of the final configuration and the final
assessment on the fresh set F (protocol_review2.md, Sections 8 to 10).

Subcommands
  select       T* for R(C2, T, CAL-F) from the CAL-F calibration subsets of the
               exploratory v5 sweep (training families only) and the batch
               timings. Writes review2_frozen_config.json.
  costs-v5     Exploratory v5: accuracy (six seeds) and cost per option of every
               learned configuration and of the baselines, per held-out family.
  final        Final assessment on F with the frozen configuration: fit and
               calibrate on the v5 rows of the two training families, score
               the F rows of the held-out family. Refuses to run unless the
               frozen configuration is committed and the F hashes match.
  costs-final  Cost per option on F, end-to-end batch check, comparability
               statement and break-even volume.

Cost model: per-option time = feature + forest prediction + COS at the chosen
(filter, N), from the component tables of review2_costs.py timing
(ml_review2_timing.csv), per family and per mode. The adaptive rule uses the
measured cost of running the doubling sequence to its stop level. A direct
end-to-end measurement on the evaluation rows checks the model.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import review2 as R  # noqa: E402

BASE = R.BASE
FROZEN = os.path.join(BASE, "review2_frozen_config.json")
CSV_F = os.path.join(BASE, "dataset_fresh_r2.csv")
GRID_F = os.path.join(BASE, "price_grid_fresh_r2.npz")
GRIDS = {"price_grid_v5_r2.npz": R.GRID_V5, "price_grid_fresh_r2.npz": GRID_F}
FINAL_RUN = os.path.join(BASE, "review2_final_run.json")
F_FILES = ["dataset_fresh_r2_base.csv", "dual_oracle_fresh_r2_audit.csv",
           "dataset_fresh_r2_dual_oracle.csv", "dataset_fresh_r2.csv"]
COMPARABLE_PP = 0.5
PRED_MODE = "tree_"


# ----------------------------------------------------------------------------
# cost model
# ----------------------------------------------------------------------------

class Costs:
    def __init__(self, path=os.path.join(BASE, "ml_review2_timing.csv")):
        t = pd.read_csv(path)
        self.t = t
        cos = t[t["component"] == "cos"]
        self.cos = {(r.mode, r.family, r.filter, int(r.N)): r.us for r in cos.itertuples()}
        self.feat = {(r.mode, r.family): r.us for r in t[t["component"] == "feature"].itertuples()}
        pr = t[t["component"].str.startswith("predict_")]
        self.pred = {(r.mode, r.component[len("predict_"):], r.catalogue, int(r.trees)): r.us
                     for r in pr.itertuples()}
        ad = t[t["component"].str.startswith("adaptive_")]
        self.adapt = {(r.mode, r.component[len("adaptive_"):], r.family, r.filter, int(r.level)): r.us
                      for r in ad.itertuples()}

    def cos_us(self, mode, fam, f, N):
        if mode == "batch":
            f = "none" if f == "none" else "exp_p6"       # batch cost does not depend on the weights
        return self.cos[(mode, fam, f, int(N))]

    def mean_cos(self, mode, fam, filters, Ns, counts=None):
        c = np.array([self.cos_us(mode, fam, f, n) for f, n in zip(filters, Ns)])
        w = np.ones(len(c)) if counts is None else np.asarray(counts, float)
        return float((c * w).sum() / w.sum())

    def learned(self, mode, fam, catalogue, T, mean_cos, pred_mode=PRED_MODE):
        return self.feat[(mode, fam)] + self.pred[(mode, pred_mode, catalogue, T)] + mean_cos

    def adaptive(self, mode, impl, fam, f, levels):
        return float(np.mean([self.adapt[(mode, impl, fam, f, int(k))] for k in levels]))


# ----------------------------------------------------------------------------
# select: T* from training families only
# ----------------------------------------------------------------------------

def cmd_select():
    C = Costs()
    ch = pd.read_csv(os.path.join(BASE, "ml_review2_choices.csv"))
    sw = pd.read_csv(os.path.join(BASE, "ml_review2_sweep.csv"))
    cal = ch[(ch["catalogue"] == "C2") & (ch["scheme"] == "CAL-F") & (ch["part"] == "cal")]
    fams = R.FAMS
    rows = []
    for T in R.TREES:
        per_case = []
        for (seed, ho), g in cal[cal["trees"] == T].groupby(["seed", "held_out"]):
            train = [f for f in fams if f != ho]
            # calibration rows are the rows of both training families; their
            # family mix is equal up to a few rows, so the family average of the
            # training families is used for feature and COS cost
            feat = np.mean([C.feat[("batch", f)] for f in train])
            cosm = np.mean([C.mean_cos("batch", f, g["filter"], g["N"], g["count"]) for f in train])
            per_case.append(feat + C.pred[("batch", PRED_MODE, "C2", T)] + cosm)
        s = sw[(sw["catalogue"] == "C2") & (sw["scheme"] == "CAL-F") & (sw["trees"] == T)]
        assert len(per_case) == 18 and len(s) == 18, f"sweep incomplete for T={T}: {len(per_case)} cases"
        assert set(s["seed"]) == set(R.SEEDS) and set(s["held_out"]) == set(R.FAMS)
        rows.append({"trees": T, "cases": len(per_case),
                     "est_batch_us_per_option": float(np.mean(per_case)),
                     "cal_success_mean": float(s["cal_success"].mean()),
                     "cal_mean_N": float(s["cal_mean_N"].mean()),
                     "margin_median": float(s["margin"].median()),
                     "target_reached_all": bool(s["target_reached"].all())})
    tab = pd.DataFrame(rows).sort_values("trees").reset_index(drop=True)
    best = tab["est_batch_us_per_option"].min()
    within = tab[tab["est_batch_us_per_option"] <= best * 1.02]
    T_star = int(within["trees"].min())
    tab["chosen"] = tab["trees"] == T_star
    tab.to_csv(os.path.join(BASE, "ml_review2_selection.csv"), index=False)
    print(tab.round(3).to_string(index=False))
    cfg = {
        "rule": "R(C2, T*, m*) with CAL-F (protocol_review2.md Section 8)",
        "catalogue": "C2", "filters": R.CATALOGUES["C2"], "trees": T_star, "scheme": "CAL-F",
        "features": R.FEATS, "quantile": R.Q, "margins": list(R.MARGINS), "target": R.TARGET,
        "grid": [int(g) for g in R.G], "headline_seed": R.SEEDS[0], "seeds": R.SEEDS,
        "prediction_call": PRED_MODE, "comparable_pp": COMPARABLE_PP,
        "secondary": "C2 with every T; C9 and CH at T*; CAL-R",
        "selection_table": "ml_review2_selection.csv",
        "tie_rule": "exact ties in predicted N go to the first filter of the catalogue (none before exp_p6)",
        "selection_note": "T* is one global choice from the v5 CAL-F calibration subsets of all 18 "
                          "(seed, held-out family) cases, by estimated batch cost only; every margin is "
                          "calibrated on the training families of its own fold",
        "fresh_sha256": {f: sha256(os.path.join(BASE, f)) for f in F_FILES},
        "grid_prices_sha256": {k: array_sha256(v) for k, v in GRIDS.items()},
        "code_sha256": {"review2.py": sha256(os.path.join(BASE, "review2.py"))},
        "git_head_at_select": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BASE,
                                             capture_output=True, text=True).stdout.strip(),
    }
    with open(FROZEN, "w") as fh:
        json.dump(cfg, fh, indent=2)
    print(f"T* = {T_star}; wrote {FROZEN}")


def array_sha256(npz_path):
    """Hash of the price array itself (robust to re-compression of the file)."""
    z = np.load(npz_path, allow_pickle=True)
    return hashlib.sha256(np.ascontiguousarray(z["prices"]).tobytes()).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# combined data: v5 (training) + F (evaluation)
# ----------------------------------------------------------------------------

def load_combined() -> R.Data:
    v5 = pd.read_csv(R.CSV_V5)
    v5 = v5[v5["best_N_tol6"] > 0].reset_index(drop=True)
    fr = pd.read_csv(CSV_F)
    fr = fr[fr["best_N_tol6"] > 0].reset_index(drop=True)
    v5["set"], fr["set"] = "v5", "F"
    cols = [c for c in v5.columns if c in fr.columns]
    df = pd.concat([v5[cols], fr[cols]], ignore_index=True)
    z5 = np.load(R.GRID_V5, allow_pickle=True)
    zf = np.load(GRID_F, allow_pickle=True)
    assert list(z5["filters"]) == list(zf["filters"])
    os.makedirs(R.CACHE, exist_ok=True)
    path = os.path.join(R.CACHE, "combined_grid.npz")
    np.savez(path, prices=np.concatenate([z5["prices"], zf["prices"]]), filters=z5["filters"],
             n_grid=z5["n_grid"], n_label_grid=z5["n_label_grid"],
             ref_price=np.concatenate([z5["ref_price"], zf["ref_price"]]),
             model=np.concatenate([z5["model"], zf["model"]]))
    data = R.Data(df, path)
    data.prices = np.concatenate([z5["prices"], zf["prices"]])
    data.is_f = df["set"].to_numpy() == "F"
    return data


def check_frozen():
    if not os.path.exists(FROZEN):
        sys.exit("no frozen configuration")
    in_git = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=BASE,
                            capture_output=True, text=True).stdout.strip() == "true"
    if in_git:
        st = subprocess.run(["git", "status", "--porcelain", FROZEN], cwd=BASE, capture_output=True, text=True)
        tracked = subprocess.run(["git", "ls-files", FROZEN], cwd=BASE, capture_output=True, text=True)
        if st.stdout.strip() or not tracked.stdout.strip():
            sys.exit("frozen configuration is not committed unchanged")
    else:
        # outside the repository (review bundle): the git record cannot be checked,
        # the hashes below still are
        print("note: not a git work tree; checking the frozen hashes only", flush=True)
    cfg = json.load(open(FROZEN))
    for f, h in cfg["fresh_sha256"].items():
        if sha256(os.path.join(BASE, f)) != h:
            sys.exit(f"hash of {f} differs from the frozen record")
    for k, h in cfg["grid_prices_sha256"].items():
        if array_sha256(GRIDS[k]) != h:
            sys.exit(f"price array of {k} differs from the frozen record")
    for k, h in cfg["code_sha256"].items():
        if sha256(os.path.join(BASE, k)) != h:
            sys.exit(f"{k} changed after the freeze")
    expect = {"features": R.FEATS, "quantile": R.Q, "margins": list(R.MARGINS), "target": R.TARGET,
              "grid": [int(g) for g in R.G], "seeds": R.SEEDS, "filters": R.CATALOGUES["C2"]}
    for k, v in expect.items():
        if cfg[k] != v:
            sys.exit(f"frozen {k} = {cfg[k]} differs from the code ({v})")
    cfg["_frozen_file_sha256"] = sha256(FROZEN)
    return cfg


# ----------------------------------------------------------------------------
# final assessment on F
# ----------------------------------------------------------------------------

def cmd_final():
    cfg = check_frozen()
    if os.path.exists(FINAL_RUN):
        prev = json.load(open(FINAL_RUN))
        if prev["frozen_file_sha256"] != cfg["_frozen_file_sha256"]:
            sys.exit("F was already scored under a different frozen configuration")
    with open(FINAL_RUN, "w") as fh:
        json.dump({"frozen_file_sha256": cfg["_frozen_file_sha256"], "trees": cfg["trees"]}, fh, indent=2)
    data = load_combined()
    filters_all = sorted({f for c in R.CATALOGUES.values() for f in c}, key=data.filters.index)
    recs, curves, choices = [], [], []
    path = os.path.join(BASE, "ml_review2_final.csv")
    for seed in R.SEEDS:
        for ho in R.FAMS:
            t0 = time.time()
            v5 = ~data.is_f
            A, B = [f for f in R.FAMS if f != ho]
            rA = np.flatnonzero(v5 & (data.model == A))
            rB = np.flatnonzero(v5 & (data.model == B))
            rAB = np.flatnonzero(v5 & (data.model != ho))
            rH = np.flatnonzero(data.is_f & (data.model == ho))
            rng = np.random.default_rng(seed)
            perm = rng.permutation(rAB)
            cut = int(0.8 * len(perm))
            r_fit, r_cal = np.sort(perm[:cut]), np.sort(perm[cut:])
            preds = {
                "inner_A": R.fit_predict(data, rA, {"cal": rB}, seed, filters_all),
                "inner_B": R.fit_predict(data, rB, {"cal": rA}, seed, filters_all),
                "deploy_F": R.fit_predict(data, rAB, {"H": rH}, seed, filters_all),
                "calR": R.fit_predict(data, r_fit, {"cal": r_cal, "H": rH}, seed, filters_all),
            }
            rows = {"rA": rA, "rB": rB, "rAB": rAB, "rH": rH, "r_cal": r_cal}
            rc, cv, chs, cache = R.evaluate_case(data, seed, ho, rows, preds)
            np.savez_compressed(os.path.join(R.CACHE, f"final_{seed}_{ho}.npz"), **cache)
            recs += rc
            curves += cv
            choices += chs
            pd.DataFrame(recs).to_csv(path, index=False)
            pd.DataFrame(curves).to_csv(os.path.join(BASE, "ml_review2_final_margin_curve.csv"), index=False)
            pd.DataFrame(choices).to_csv(os.path.join(BASE, "ml_review2_final_choices.csv"), index=False)
            main = [r for r in rc if r["catalogue"] == "C2" and r["scheme"] == "CAL-F"
                    and r["trees"] == cfg["trees"]][0]
            print(f"F seed {seed} held-out {ho} ({time.time() - t0:.0f}s): margin {main['margin']}, "
                  f"success {main['heldout_success']:.2f}, mean N {main['heldout_mean_N']:.0f}", flush=True)
    # baselines on F, calibrated on the v5 rows of the training families
    out, curve = [], []
    for ho in R.FAMS:
        tr = np.flatnonzero(~data.is_f & (data.model != ho))
        te = np.flatnonzero(data.is_f & (data.model == ho))
        for f in ("none", "exp_p6"):
            i = data.fidx[f]
            succ_tr = data.ok[tr, i, :].mean(0)
            reach = np.flatnonzero(succ_tr >= R.TARGET)
            j_fix = int(reach[0]) if len(reach) else len(R.G) - 1
            fn = np.full(len(te), f)
            for jj, N in enumerate(R.G):
                curve.append({"held_out": ho, "filter": f, "N": int(N),
                              "train_success": float(succ_tr[jj] * 100),
                              "heldout_success": float(data.ok[te, i, jj].mean() * 100)})
            out.append({"held_out": ho, "method": f"fixed {f}, N calibrated on training families",
                        "N_fix": int(R.G[j_fix]), "train_success": float(succ_tr[j_fix] * 100),
                        **R.metrics(data, te, fn, np.full(len(te), j_fix))})
            for delta in (1e-6, 1e-7):
                j_ad, stop = R.adaptive(data, te, f, delta)
                out.append({"held_out": ho, "method": f"adaptive doubling {f}, delta={delta:g}",
                            "mean_levels": float(stop.mean() + 1),
                            "levels": json.dumps(np.bincount(stop, minlength=8).tolist()),
                            **R.metrics(data, te, fn, j_ad)})
    pd.DataFrame(out).to_csv(os.path.join(BASE, "ml_review2_final_baselines.csv"), index=False)
    pd.DataFrame(curve).to_csv(os.path.join(BASE, "ml_review2_final_fixed_curve.csv"), index=False)
    print(pd.DataFrame(out)[["held_out", "method", "N_fix", "success", "mean_N", "err_max"]].to_string(index=False))


# ----------------------------------------------------------------------------
# cost tables (exploratory v5 or final F)
# ----------------------------------------------------------------------------

def cost_table(sweep_csv, choices_csv, baselines_csv, data, eval_mask, out_csv, label):
    """One row per (method, seed, held-out family): accuracy and time per option."""
    C = Costs()
    sw = pd.read_csv(sweep_csv)
    ch = pd.read_csv(choices_csv)
    ch = ch[ch["part"] == "heldout"]
    keys = ["catalogue", "trees", "scheme", "seed", "held_out"]
    cm = {}
    for k, g in ch.groupby(keys):
        fam = k[4]
        for mode in ("single", "batch"):
            cm[(mode,) + k] = C.mean_cos(mode, fam, g["filter"], g["N"], g["count"])
    rows = []
    for r in sw.itertuples():
        k = (r.catalogue, int(r.trees), r.scheme, int(r.seed), r.held_out)
        rec = {"set": label, "method": f"learned {r.catalogue} T={int(r.trees)} {r.scheme}",
               "kind": "learned", "catalogue": r.catalogue, "trees": int(r.trees), "scheme": r.scheme,
               "seed": int(r.seed), "held_out": r.held_out, "n": int(r.heldout_n), "margin": r.margin,
               "success": r.heldout_success, "stable_success": r.heldout_stable_success,
               "mean_N": r.heldout_mean_N, "err_p99": r.heldout_err_p99,
               "err_p999": r.heldout_err_p999, "err_max": r.heldout_err_max,
               "n_fail": r.heldout_n_fail, "fail_err_over_eps_median": r.heldout_fail_err_over_eps_median,
               "fail_err_over_eps_max": r.heldout_fail_err_over_eps_max,
               "q90_coverage": r.heldout_q90_coverage}
        for mode in ("single", "batch"):
            c = cm[(mode,) + k]
            rec[f"{mode}_us"] = C.learned(mode, r.held_out, r.catalogue, int(r.trees), c)
            rec[f"{mode}_us_estimator_call"] = C.learned(mode, r.held_out, r.catalogue, int(r.trees), c,
                                                         pred_mode="estimator")
            rec[f"{mode}_us_free_prediction"] = C.feat[(mode, r.held_out)] + c
            rec[f"{mode}_us_cos_only"] = c
        rows.append(rec)
    bl = pd.read_csv(baselines_csv)
    for r in bl.itertuples():
        te = np.flatnonzero(eval_mask & (data.model == r.held_out))
        f = "none" if " none" in r.method else "exp_p6"
        rec = {"set": label, "method": r.method, "seed": -1, "held_out": r.held_out, "n": int(r.n),
               "filter": f, "success": r.success, "stable_success": r.stable_success, "mean_N": r.mean_N,
               "err_p99": r.err_p99, "err_p999": r.err_p999, "err_max": r.err_max, "n_fail": r.n_fail,
               "fail_err_over_eps_median": r.fail_err_over_eps_median,
               "fail_err_over_eps_max": r.fail_err_over_eps_max}
        if r.method.startswith("fixed"):
            rec.update({"kind": "fixed", "N_fix": int(r.N_fix)})
            for mode in ("single", "batch"):
                rec[f"{mode}_us"] = C.cos_us(mode, r.held_out, f, int(r.N_fix))
            rows.append(rec)
        else:
            delta = float(r.method.split("delta=")[1])
            _, stop = R.adaptive(data, te, f, delta)
            for impl in ("independent", "reuse"):
                rr = dict(rec)
                rr.update({"kind": "adaptive", "delta": delta, "method": f"{r.method} [{impl}]"})
                for mode in ("single", "batch"):
                    rr[f"{mode}_us"] = C.adaptive(mode, impl, r.held_out, f, stop)
                rows.append(rr)
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


TIME_COLS = ["single_us", "batch_us", "single_us_estimator_call", "batch_us_estimator_call",
             "single_us_free_prediction", "batch_us_free_prediction"]


def row_arrays(r, data, eval_mask, cache_path):
    """(rows, filter index, grid index) with which a tab row priced its options."""
    te = np.flatnonzero(eval_mask & (data.model == r["held_out"]))
    if r["kind"] == "learned":
        z = np.load(cache_path(int(r["seed"]), r["held_out"]))
        key = f"{r['catalogue']}|{int(r['trees'])}|{r['scheme']}"
        rows = z["rows_H"]
        assert np.array_equal(rows, te)
        return rows, z[key + "|f"].astype(int), z[key + "|j"].astype(int)
    fi = np.full(len(te), data.fidx[r["filter"]])
    if r["kind"] == "fixed":
        return te, fi, np.full(len(te), int(np.flatnonzero(R.G == r["N_fix"])[0]))
    j, _ = R.adaptive(data, te, r["filter"], float(r["delta"]))
    return te, fi, j


def pooled_stats(rows, fi, j, data):
    err = data.err[rows, fi, j]
    hit = err < R.TOL
    out = {"n": int(len(rows)), "success": float(hit.mean() * 100),
           "stable_success": float(data.stable[rows, fi, j].mean() * 100),
           "mean_N": float(R.G[j].mean()), "err_p99": float(np.quantile(err, 0.99)),
           "err_p999": float(np.quantile(err, 0.999)), "err_max": float(err.max()),
           "n_fail": int((~hit).sum())}
    ratio = err[~hit] / R.TOL
    out["fail_err_over_eps_median"] = float(np.median(ratio)) if len(ratio) else 0.0
    out["fail_err_over_eps_max"] = float(ratio.max()) if len(ratio) else 0.0
    out["n_fail_gt_10eps"] = int((ratio > 10).sum())
    out["n_fail_gt_100eps"] = int((ratio > 100).sum())
    return out


def summarise(tab: pd.DataFrame, data, eval_mask, cache_path, out_csv):
    """Two scopes. 'headline': the headline seed (baselines have no seed).
    'six-seed mean': mean over the six seeds. Per held-out family the values
    come from the per-family metrics; the 'pooled' row is computed over all
    rows of the three held-out families together (true pooled percentiles,
    maximum and failure count; times weighted by rows)."""
    num = ["n", "success", "stable_success", "mean_N", "err_p99", "err_p999", "err_max", "n_fail",
           "fail_err_over_eps_median", "fail_err_over_eps_max", "n_fail_gt_10eps", "n_fail_gt_100eps",
           "margin", "q90_coverage"] + TIME_COLS
    num = [c for c in num if c in tab.columns]
    pooled = []
    for (method, seed), g in tab.groupby(["method", "seed"]):
        if set(g["held_out"]) != set(R.FAMS):
            continue
        arrs = [row_arrays(r, data, eval_mask, cache_path) for _, r in g.iterrows()]
        rows = np.concatenate([a[0] for a in arrs])
        fi = np.concatenate([a[1] for a in arrs])
        j = np.concatenate([a[2] for a in arrs])
        rec = {"method": method, "seed": seed, "held_out": "pooled", **pooled_stats(rows, fi, j, data)}
        w = g["n"].to_numpy(float)
        for c in TIME_COLS:
            if c in g.columns and g[c].notna().all():
                rec[c] = float((g[c].to_numpy() * w).sum() / w.sum())
        pooled.append(rec)
    full = pd.concat([tab, pd.DataFrame(pooled)], ignore_index=True)
    head = full[full["seed"].isin([R.SEEDS[0], -1])].copy()
    head["scope"] = "headline"
    mean = full.groupby(["method", "held_out"])[num].mean(numeric_only=True).reset_index()
    mx = full.groupby(["method", "held_out"])["err_max"].max().reset_index().rename(
        columns={"err_max": "err_max_over_seeds"})
    nf = full.groupby(["method", "held_out"])["n_fail"].max().reset_index().rename(
        columns={"n_fail": "n_fail_max_over_seeds"})
    mean = mean.merge(mx, on=["method", "held_out"]).merge(nf, on=["method", "held_out"])
    mean["scope"] = "six-seed mean"
    res = pd.concat([head, mean], ignore_index=True)
    res.to_csv(out_csv, index=False)
    return res


def cmd_costs_v5():
    data = R.load_v5()
    z = np.load(R.GRID_V5, allow_pickle=True)
    data.prices = z["prices"]
    mask = np.ones(len(data.df), bool)
    tab = cost_table(os.path.join(BASE, "ml_review2_sweep.csv"), os.path.join(BASE, "ml_review2_choices.csv"),
                     os.path.join(BASE, "ml_review2_baselines.csv"), data, mask,
                     os.path.join(BASE, "ml_review2_cost_v5.csv"), "v5 exploratory")
    res = summarise(tab, data, mask, lambda sd, ho: os.path.join(R.CACHE, f"heldout_{sd}_{ho}.npz"),
                    os.path.join(BASE, "ml_review2_cost_v5_summary.csv"))
    show = res[(res["held_out"] == "pooled") & (res["scope"] == "six-seed mean")].sort_values("batch_us")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(show[["method", "success", "mean_N", "err_p999", "err_max_over_seeds", "single_us",
                    "batch_us", "single_us_free_prediction"]].round(4).to_string(index=False))


def comparability(res, main):
    out = []
    for scope in ("headline", "six-seed mean"):
        t = res[res["scope"] == scope]
        for ho in list(R.FAMS) + ["pooled"]:
            m = t[(t["method"] == main) & (t["held_out"] == ho)].iloc[0]
            for b in t[(t["held_out"] == ho) & ~t["method"].str.startswith("learned")].itertuples():
                for mode in ("single", "batch"):
                    comp = m["success"] >= b.success - COMPARABLE_PP
                    cheaper = m[f"{mode}_us"] < getattr(b, f"{mode}_us")
                    out.append({"scope": scope, "held_out": ho, "mode": mode, "baseline": b.method,
                                "learned_success": m["success"], "baseline_success": b.success,
                                "learned_us": m[f"{mode}_us"], "baseline_us": getattr(b, f"{mode}_us"),
                                "comparable_reliability": bool(comp), "learned_cheaper": bool(cheaper),
                                "reduces_cost_at_comparable_reliability": bool(comp and cheaper)})
    return pd.DataFrame(out)


def oneoff_costs(T):
    """Single-thread one-off cost (seconds) of each method, for a held-out fold
    with two training families (~56,000 v5 rows)."""
    one = pd.read_csv(os.path.join(BASE, "ml_review2_oneoff.csv"))
    lab = one[one["family"].isin(R.FAMS) & one["component"].str.contains("reference|dual|grid row|label sweep")]
    per_row = lab.groupby("component")["seconds"].mean()
    t_label = (per_row["reference price (COS N=4096, L=12)"] + per_row["dual-oracle check"]
               + per_row["price grid row (12 filters x 16 N)"])
    fits = one[one["component"].str.startswith("forest fit")]
    c2 = fits[fits["filter"].isin(R.CATALOGUES["C2"]) & (fits["trees"] == T)]
    t_fit_both = float(c2[c2["component"] == "forest fit, both"]["seconds"].sum())
    t_fit_inner = float(c2[c2["component"] == "forest fit, inner"]["seconds"].sum())
    cal = one[one["component"].str.startswith("CAL-F calibration") & (one["trees"] == T)]
    t_cal = float(cal["seconds"].sum())
    n_train = int(round(84_134 * 2 / 3))
    return {"n_train": n_train, "label_seconds_per_row": float(t_label),
            "learned": n_train * t_label + t_fit_both + t_fit_inner + t_cal,
            "learned_fits_and_calibration": t_fit_both + t_fit_inner + t_cal,
            "fixed": n_train * t_label, "adaptive": 0.0}


def break_even(res, comp, cfg, out_csv):
    """Protocol Section 10: one-off cost of the learner divided by the per-option
    saving against the cheapest baseline of comparable reliability. Also the
    incremental version (learner one-off minus the baseline's own one-off)."""
    oc = oneoff_costs(int(cfg["trees"]))
    main = f"learned C2 T={cfg['trees']} CAL-F"
    rows = []
    for scope in ("headline", "six-seed mean"):
        for mode in ("single", "batch"):
            c = comp[(comp["scope"] == scope) & (comp["held_out"] == "pooled") & (comp["mode"] == mode)
                     & comp["comparable_reliability"]]
            if c.empty:
                rows.append({"scope": scope, "mode": mode, "baseline": "none comparable",
                             "saving_us_per_option": np.nan, "break_even_options": np.inf})
                continue
            b = c.sort_values("baseline_us").iloc[0]
            saving = b["baseline_us"] - b["learned_us"]
            base_oneoff = oc["fixed"] if b["baseline"].startswith("fixed") else oc["adaptive"]
            rows.append({"scope": scope, "mode": mode, "baseline": b["baseline"],
                         "baseline_success": b["baseline_success"], "learned_success": b["learned_success"],
                         "saving_us_per_option": saving, "learned_oneoff_seconds": oc["learned"],
                         "baseline_oneoff_seconds": base_oneoff,
                         "break_even_options": oc["learned"] * 1e6 / saving if saving > 0 else np.inf,
                         "break_even_options_incremental":
                             (oc["learned"] - base_oneoff) * 1e6 / saving if saving > 0 else np.inf})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    pd.DataFrame([oc]).to_csv(out_csv.replace(".csv", "_oneoff.csv"), index=False)
    return out


def cmd_costs_final():
    cfg = check_frozen()
    data = load_combined()
    tab = cost_table(os.path.join(BASE, "ml_review2_final.csv"), os.path.join(BASE, "ml_review2_final_choices.csv"),
                     os.path.join(BASE, "ml_review2_final_baselines.csv"), data, data.is_f,
                     os.path.join(BASE, "ml_review2_cost_final.csv"), "F final")
    res = summarise(tab, data, data.is_f, lambda sd, ho: os.path.join(R.CACHE, f"final_{sd}_{ho}.npz"),
                    os.path.join(BASE, "ml_review2_cost_final_summary.csv"))
    main = f"learned C2 T={cfg['trees']} CAL-F"
    comp = comparability(res, main)
    comp.to_csv(os.path.join(BASE, "ml_review2_comparability.csv"), index=False)
    be = break_even(res, comp, cfg, os.path.join(BASE, "ml_review2_break_even.csv"))
    show = res[(res["held_out"] == "pooled") & (res["scope"] == "headline")].sort_values("batch_us")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(show[["method", "success", "mean_N", "err_p999", "err_max", "single_us", "batch_us"]]
              .round(4).to_string(index=False))
        print(comp.query("held_out == 'pooled'").round(2).to_string(index=False))
        print(be.round(2).to_string(index=False))


# ----------------------------------------------------------------------------
# e2e: direct end-to-end measurement that checks the cost model
# ----------------------------------------------------------------------------

def cmd_e2e(which: str, n_single: int = 150):
    """Measure the main methods end to end on the evaluation rows of each
    held-out family (headline seed) and compare with the cost model."""
    import review2_costs as RC
    if which == "final":
        cfg = check_frozen()
        data = load_combined()
        eval_mask = data.is_f
        bl = pd.read_csv(os.path.join(BASE, "ml_review2_final_baselines.csv"))
        T = int(cfg["trees"])
    else:
        data = R.load_v5()
        data.prices = np.load(R.GRID_V5, allow_pickle=True)["prices"]
        eval_mask = np.ones(len(data.df), bool)
        bl = pd.read_csv(os.path.join(BASE, "ml_review2_baselines.csv"))
        T = int(json.load(open(FROZEN))["trees"]) if os.path.exists(FROZEN) else 25
    Cm = Costs()
    seed = R.SEEDS[0]
    cat = R.CATALOGUES["C2"]
    rng = np.random.default_rng(seed)
    out = []
    for ho in R.FAMS:
        A, B = [f for f in R.FAMS if f != ho]
        train = np.flatnonzero(~eval_mask & (data.model != ho)) if which == "final" else \
            np.flatnonzero(data.model != ho)
        rA = train[data.model[train] == A]
        rB = train[data.model[train] == B]
        te = np.flatnonzero(eval_mask & (data.model == ho))
        # learned rule: margin from CAL-F, deployed forests on both families
        pa = R.fit_predict(data, rA, {"cal": rB}, seed, cat)
        pb = R.fit_predict(data, rB, {"cal": rA}, seed, cat)
        fa, na = R.decide(pa, cat, "cal", T)
        fb, nb = R.decide(pb, cat, "cal", T)
        m_star, _, _ = R.calibrate(data, np.concatenate([rB, rA]), np.concatenate([fa, fb]),
                                   np.concatenate([na, nb]))
        X = data.df[R.FEATS].to_numpy()
        forests = {}
        for f in cat:
            y = data.first_lab[train, data.fidx[f]]
            mk = y > 0
            forests[f] = R.fit_forest(X[train][mk], np.log(y[mk].astype(float)), seed)
            forests[f].set_params(n_jobs=1)
        sub = data.df.iloc[te]
        bt = RC.Batch(sub)
        # batch, end to end (median of three runs)
        def learned_batch():
            feat = bt.feature()
            Xb = np.column_stack([feat, sub["moneyness"].to_numpy(), sub["T"].to_numpy()])
            fnames, nhat = RC.predict_rule(forests, cat, Xb, T, mode=PRED_MODE)
            j = R.ceil_grid_index(m_star * nhat)
            price = np.empty(len(te))
            for (f, jj) in sorted(set(zip(fnames.tolist(), j.tolist()))):
                idx = np.flatnonzero((fnames == f) & (j == jj))
                price[idx] = bt.sub(idx).price(f, int(R.G[jj]))
            return feat, fnames, j, price
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            feat, fnames, j, price = learned_batch()
            ts.append(time.perf_counter() - t0)
        t_learn = float(np.median(ts)) / len(te) * 1e6
        assert np.allclose(feat, sub["cf_alg_order"].to_numpy(), atol=1e-9)
        err = np.abs(price - sub["ref_price"].to_numpy())
        ok = err < R.TOL
        ok_grid = R.success(data, te, fnames, j)
        clear = np.abs(err - R.TOL) > 1e-12          # ignore rows within 1e-12 of the tolerance
        assert (ok[clear] == ok_grid[clear]).all(), "end-to-end prices disagree with the price grid"
        model_learn = Cm.learned("batch", ho, "C2", T, Cm.mean_cos("batch", ho, fnames, R.G[j]))
        out.append({"set": which, "held_out": ho, "mode": "batch", "method": f"learned C2 T={T} CAL-F",
                    "measured_us": t_learn, "model_us": model_learn, "success": ok.mean() * 100,
                    "margin": m_star})
        for r in bl[bl["held_out"] == ho].itertuples():
            f = "none" if " none" in r.method else "exp_p6"
            if r.method.startswith("fixed"):
                t = float(np.median([RC._t(lambda: bt.price(f, int(r.N_fix)), 1) for _ in range(3)])) \
                    / len(te) * 1e6
                out.append({"set": which, "held_out": ho, "mode": "batch", "method": r.method,
                            "measured_us": t, "model_us": Cm.cos_us("batch", ho, f, int(r.N_fix))})
            else:
                delta = float(r.method.split("delta=")[1])
                for reuse in (False, True):
                    _, lev = RC.adaptive_batch(bt, f, delta, reuse=reuse)
                    t = float(np.median([RC._t(lambda: RC.adaptive_batch(bt, f, delta, reuse=reuse), 1)
                                         for _ in range(3)])) / len(te) * 1e6
                    impl = "reuse" if reuse else "independent"
                    out.append({"set": which, "held_out": ho, "mode": "batch",
                                "method": f"{r.method} [{impl}]", "measured_us": t,
                                "model_us": Cm.adaptive("batch", impl, ho, f, lev)})
        # single option, end to end, on a sample of rows
        samp = rng.choice(len(te), min(n_single, len(te)), replace=False)
        ones = [RC.One(sub.iloc[i]) for i in samp]
        ts, mc = [], []
        for o in ones:
            def run(o=o):
                x = np.array([[o.feature(), float(o.row["moneyness"]), o.T]])
                fn, nh = RC.predict_rule(forests, cat, x, T, mode=PRED_MODE)
                jj = int(R.ceil_grid_index(m_star * nh)[0])
                return o.cos(str(fn[0]), int(R.G[jj])), str(fn[0]), int(R.G[jj])
            _, fsel, Nsel = run()
            ts.append(RC._t(run, 3))
            mc.append(Cm.cos_us("single", ho, fsel, Nsel))
        # the model of a median option: median COS component over the sample
        out.append({"set": which, "held_out": ho, "mode": "single", "method": f"learned C2 T={T} CAL-F",
                    "measured_us": float(np.median(ts) * 1e6),
                    "model_us": Cm.learned("single", ho, "C2", T, float(np.median(mc)))})
        for f in ("none", "exp_p6"):
            for delta in (1e-6,):
                for impl in ("independent", "reuse"):
                    fn = "adaptive_independent" if impl == "independent" else "adaptive_reuse"
                    ts = [RC._t(lambda o=o: getattr(o, fn)(f, delta), 3) for o in ones]
                    lev = [getattr(o, fn)(f, delta)[1] for o in ones]
                    out.append({"set": which, "held_out": ho, "mode": "single",
                                "method": f"adaptive doubling {f}, delta=1e-06 [{impl}]",
                                "measured_us": float(np.median(ts) * 1e6),
                                "model_us": float(np.median([Cm.adaptive("single", impl, ho, f, [l_]) for l_ in lev]))})
        print(f"e2e {which} {ho} done", flush=True)
    res = pd.DataFrame(out)
    res["model_over_measured"] = res["model_us"] / res["measured_us"]
    res["within_15pct"] = res["model_over_measured"].between(0.85, 1.15)
    res.to_csv(os.path.join(BASE, f"ml_review2_e2e_{which}.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "costs-v5", "final", "costs-final", "e2e-v5", "e2e-final"])
    args = ap.parse_args()
    t0 = time.time()
    if args.cmd.startswith("e2e"):
        cmd_e2e(args.cmd.split("-")[1])
    else:
        {"select": cmd_select, "costs-v5": cmd_costs_v5, "final": cmd_final,
         "costs-final": cmd_costs_final}[args.cmd]()
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
