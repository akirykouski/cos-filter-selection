"""Execution cost of the learned rule, fixed-N COS and adaptive COS
(protocol_review2.md, Section 10).

Scope of every timing: the model parameters of an option are given, with its
characteristic function and cumulants prepared (this is common to all
methods and not timed). Timed is everything a method needs to return a price:
for the learned rule the feature cf_alg_order, the forest prediction and one
COS price; for the fixed rule one COS price; for the adaptive rule the COS
prices of the doubling sequence until it stops. All timings are single
threaded (thread variables set to 1 before NumPy is imported, forests with
n_jobs = 1).

Two modes.
  single  One option at a time in Python, with the original pricer
          cos_filters.cos_put_price and alg_order of pathA_E1_smoothness.py.
  batch   Many options at once, vectorised with NumPy: features for the whole
          batch, one forest call per tree for the whole batch, COS grouped by
          (family, filter, N). The batch pricer is checked against
          cos_put_price before any timing (`validate`).

Adaptive doubling (N = 32, 64, ..., 4096, stop at the first k >= 1 with
|P(N_k) - P(N_{k-1})| < delta) is timed in two implementations:
  independent  every level is a full COS price at N_k;
  reuse        the terms of the series are computed once: level k only adds
               the terms N_{k-1}+1..N_k (characteristic function and payoff
               coefficients), and the price at N_k is a weighted sum of the
               stored terms. With no filter this is a running sum.

Subcommands
  validate  batch pricer, batch feature and the reuse procedure against the
            original code; tree_.predict against estimator.predict.
  timing    component cost tables -> ml_review2_timing.csv
  oneoff    one-off costs (labels, forest fits, calibration) -> ml_review2_oneoff.csv
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.special import gamma as gamma_fn  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402

import cos_filters  # noqa: E402
from cos_filters import apply_filter, cos_put_price, filter_exponential  # noqa: E402
from pathA_E1_smoothness import U as FEAT_U, _A as FEAT_A, alg_order  # noqa: E402
from pathA_evaluate import make_chf_cum  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
L = 10.0
G = [24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
ADAPT_SEQ = [32, 64, 128, 256, 512, 1024, 2048, 4096]
FAMS = ("VG", "CGMY", "NIG")
HIGH_ORDER = {"exp_p8": 8, "exp_p12": 12, "exp_p16": 16}
ALL_FILTERS = list(cos_filters.FILTER_REGISTRY) + list(HIGH_ORDER)
# the high-order filters are registered in this process only, so that the
# original pricer can be timed with them
for _f, _p in HIGH_ORDER.items():
    cos_filters.FILTER_REGISTRY.setdefault(_f, (_f, lambda eta, p=_p: filter_exponential(eta, p), _p))
FEATS = ["cf_alg_order", "moneyness", "T"]
_FEAT_PINV = np.linalg.pinv(FEAT_A)[0]          # slope row of the least-squares fit


def weights(f: str, N: int) -> np.ndarray:
    k = np.arange(N + 1)
    if f == "none":
        return np.ones(N + 1)
    return apply_filter(f, k, N)


_WCACHE: dict = {}


def wvec(f, N):
    key = (f, N)
    if key not in _WCACHE:
        _WCACHE[key] = weights(f, N)
    return _WCACHE[key]


# ----------------------------------------------------------------------------
# vectorised characteristic functions (same formulas as cos_filters)
# ----------------------------------------------------------------------------

class Batch:
    """A batch of options of one family, with all per-option constants."""

    def __init__(self, df: pd.DataFrame):
        fams = df["model"].unique()
        assert len(fams) == 1
        self.fam = str(fams[0])
        self.n = len(df)
        col = lambda c: df[c].to_numpy(dtype=float)[:, None]
        self.T, self.r = col("T"), col("r")
        self.S0, self.K = df["S0"].to_numpy(float), df["K"].to_numpy(float)
        if self.fam == "VG":
            self.sigma, self.nu, self.theta = col("vg_sigma"), col("vg_nu"), col("vg_theta")
        elif self.fam == "CGMY":
            self.C, self.Gp, self.M, self.Y = col("cgmy_C"), col("cgmy_G"), col("cgmy_M"), col("cgmy_Y")
            self.gY = gamma_fn(-self.Y)
        else:
            self.alpha, self.beta, self.delta = col("nig_alpha"), col("nig_beta"), col("nig_delta")
        # cumulants and truncation range: prepared, not timed (as for cos_put_price)
        cums = np.array([make_chf_cum(r)[1] for _, r in df.iterrows()])
        c1, c2, c4 = cums[:, 0], cums[:, 1], cums[:, 2]
        half = L * np.sqrt(np.abs(c2) + np.sqrt(np.abs(c4)))
        self.x0 = np.log(self.S0 / self.K)
        self.a = c1 - half + self.x0
        self.b = c1 + half + self.x0
        self.width = self.b - self.a
        self.disc = np.exp(-self.r[:, 0] * self.T[:, 0])

    def sub(self, idx):
        out = Batch.__new__(Batch)
        for k, v in self.__dict__.items():
            out.__dict__[k] = v[idx] if isinstance(v, np.ndarray) else v
        out.n = len(idx)
        return out

    def chf(self, u):
        """Characteristic function of log(S_T/S_0) at u (n, m)."""
        T, r = self.T, self.r
        if self.fam == "VG":
            s, nu, th = self.sigma, self.nu, self.theta
            omega = np.log(1.0 - th * nu - 0.5 * s * s * nu) / nu
            return np.exp(1j * u * (r + omega) * T) * (1.0 - 1j * u * th * nu + 0.5 * s * s * u * u * nu) ** (-T / nu)
        if self.fam == "CGMY":
            C, Gp, M, Y, gY = self.C, self.Gp, self.M, self.Y, self.gY
            omega = -C * gY * ((M - 1.0) ** Y - M ** Y + (Gp + 1.0) ** Y - Gp ** Y)
            psi = C * gY * ((M - 1j * u) ** Y - M ** Y + (Gp + 1j * u) ** Y - Gp ** Y)
            return np.exp(1j * u * (r + omega) * T + T * psi)
        a, b, d = self.alpha, self.beta, self.delta
        omega = d * (np.sqrt(a * a - (b + 1.0) ** 2) - np.sqrt(a * a - b * b))
        psi = d * (np.sqrt(a * a - b * b) - np.sqrt(a * a - (b + 1j * u) ** 2))
        return np.exp(1j * u * (r + omega) * T + T * psi)

    def terms(self, k_lo: int, k_hi: int) -> np.ndarray:
        """Series terms Re(phi(u_k) e^{i u_k (x0 - a)}) g_k for k = k_lo..k_hi
        (the k = 0 term halved), shape (n, k_hi - k_lo + 1)."""
        k = np.arange(k_lo, k_hi + 1, dtype=float)[None, :]
        width = self.width[:, None]
        a = self.a[:, None]
        u = k * np.pi / width
        d = np.minimum(0.0, self.b)[:, None]
        c = a
        om = u
        cd, cc = np.cos(om * (d - a)), np.cos(om * (c - a))
        sd, sc = np.sin(om * (d - a)), np.sin(om * (c - a))
        ed, ec = np.exp(d), np.exp(c)
        chi = (cd * ed - cc * ec + om * sd * ed - om * sc * ec) / (1.0 + om * om)
        with np.errstate(divide="ignore", invalid="ignore"):
            psi = np.where(k > 0, (sd - sc) * width / (k * np.pi), d - c)
        g = 2.0 * self.K[:, None] / width * (-chi + psi)
        g = np.where(a < 0.0, g, 0.0)
        with np.errstate(all="ignore"):
            base = (self.chf(u) * np.exp(1j * u * (self.x0[:, None] - a))).real * g
        if k_lo == 0:
            base[:, 0] *= 0.5
        return base

    def price(self, f: str, N: int, chunk_elems: int = 4_000_000) -> np.ndarray:
        out = np.empty(self.n)
        step = max(1, chunk_elems // (N + 1))
        w = wvec(f, N)
        for s in range(0, self.n, step):
            sb = self.sub(np.arange(s, min(self.n, s + step)))
            out[s:s + sb.n] = sb.disc * (sb.terms(0, N) @ w)
        return out

    def feature(self) -> np.ndarray:
        """cf_alg_order for the whole batch (same least-squares fit as alg_order)."""
        val = np.maximum(np.abs(self.chf(np.broadcast_to(FEAT_U, (self.n, len(FEAT_U))))), 1e-300)
        slope = np.log(val) @ _FEAT_PINV
        return np.clip(-slope, 0.0, 1e3)


def adaptive_batch(bt: Batch, f: str, delta: float, reuse: bool, chunk_rows: int = 1000):
    """Vectorised adaptive doubling; returns (price, stop level index)."""
    price = np.empty(bt.n)
    level = np.empty(bt.n, int)
    top = len(ADAPT_SEQ) - 1
    for s in range(0, bt.n, chunk_rows):
        sb = bt.sub(np.arange(s, min(bt.n, s + chunk_rows)))
        act = np.arange(sb.n)            # rows of this chunk still running
        prev = store = run = None
        for k, N in enumerate(ADAPT_SEQ):
            sa = sb.sub(act)
            if reuse:
                lo = 0 if k == 0 else ADAPT_SEQ[k - 1] + 1
                new = sa.terms(lo, N)
                if f == "none":
                    run = sa.disc * new.sum(1) if run is None else run + sa.disc * new.sum(1)
                    cur = run
                else:
                    store = new if store is None else np.concatenate([store, new], axis=1)
                    cur = sa.disc * (store @ wvec(f, N))
            else:
                cur = sa.disc * (sa.terms(0, N) @ wvec(f, N))
            if k == 0:
                prev = cur
                continue
            with np.errstate(invalid="ignore"):
                done = (np.abs(cur - prev) < delta) | (k == top)
            price[s + act[done]] = cur[done]
            level[s + act[done]] = k
            keep = ~done
            if not keep.any():
                break
            act, prev = act[keep], cur[keep]
            if reuse:
                if f == "none":
                    run = run[keep]
                else:
                    store = store[keep]
    return price, level


# ----------------------------------------------------------------------------
# single-option procedures (original pricer)
# ----------------------------------------------------------------------------

class One:
    """One option with its chf and cumulants prepared (not timed)."""

    def __init__(self, row):
        self.row = row
        self.chf, self.cum = make_chf_cum(row)
        self.S0, self.K = float(row["S0"]), float(row["K"])
        self.T, self.r = float(row["T"]), float(row["r"])

    def cos(self, f, N):
        return cos_put_price(chf=self.chf, cumulants=self.cum, S0=self.S0, K=self.K,
                             T=self.T, r=self.r, N=int(N), L=L, filter_name=f)

    def feature(self):
        return alg_order(self.chf)

    def _setup(self):
        """Truncation range and discount, as cos_put_price computes them per call."""
        c1, c2, c4 = self.cum
        half = L * math.sqrt(abs(c2) + math.sqrt(abs(c4)))
        x0 = math.log(self.S0 / self.K)
        a, b = c1 - half + x0, c1 + half + x0
        return x0, a, b, b - a, math.exp(-self.r * self.T)

    def terms(self, k_lo, k_hi, setup=None):
        """Series terms for k = k_lo..k_hi only: characteristic function and
        put payoff coefficients (closed form of cos_filters._put_cosine_coeffs)
        are evaluated at the new frequencies only."""
        x0, a, b, width, _ = setup or self._setup()
        k = np.arange(k_lo, k_hi + 1, dtype=float)
        u = k * np.pi / width
        if a >= 0.0:
            g = np.zeros(len(k))
        else:
            d, c = min(0.0, b), a
            cd, cc = np.cos(u * (d - a)), np.cos(u * (c - a))
            sd, sc = np.sin(u * (d - a)), np.sin(u * (c - a))
            chi = (cd * math.exp(d) - cc * math.exp(c) + u * sd * math.exp(d)
                   - u * sc * math.exp(c)) / (1.0 + u * u)
            with np.errstate(divide="ignore", invalid="ignore"):
                psi = np.where(k > 0, (sd - sc) * width / (k * np.pi), d - c)
            g = 2.0 * self.K / width * (-chi + psi)
        base = (self.chf(u) * np.exp(1j * u * (x0 - a))).real * g
        if k_lo == 0:
            base[0] *= 0.5
        return base

    def adaptive_independent(self, f, delta, max_level=None):
        prev = None
        top = len(ADAPT_SEQ) - 1 if max_level is None else max_level
        for k, N in enumerate(ADAPT_SEQ[: top + 1]):
            cur = self.cos(f, N)
            if k > 0 and (abs(cur - prev) < delta or k == top):
                return cur, k
            prev = cur
        return cur, top

    def adaptive_reuse(self, f, delta, max_level=None):
        """Doubling with term reuse. Truncation range and filter weights are
        computed inside the call, as cos_put_price does for the other methods."""
        top = len(ADAPT_SEQ) - 1 if max_level is None else max_level
        setup = self._setup()
        disc = setup[4]
        store = None
        prev = None
        for k, N in enumerate(ADAPT_SEQ[: top + 1]):
            lo = 0 if k == 0 else ADAPT_SEQ[k - 1] + 1
            new = self.terms(lo, N, setup)
            if f == "none":
                cur = (0.0 if prev is None else prev) + disc * float(new.sum())
            else:
                store = new if store is None else np.concatenate([store, new])
                cur = disc * float(store @ weights(f, N))
            if k > 0 and (abs(cur - prev) < delta or k == top):
                return cur, k
            prev = cur
        return cur, top


# ----------------------------------------------------------------------------
# forests: per-tree predictions
# ----------------------------------------------------------------------------

def predict_rule(forests: dict, catalogue, X, T, mode="tree_", q=0.90):
    """Learned decision for rows X: (filter names, predicted N)."""
    names = [f for f in catalogue if f in forests]
    mats = []
    if mode == "tree_":
        X32 = np.ascontiguousarray(X, dtype=np.float32)
    for f in names:
        if mode == "tree_":
            tp = np.stack([t.tree_.predict(X32)[:, 0] for t in forests[f].estimators_[:T]])
        else:
            tp = np.stack([t.predict(X) for t in forests[f].estimators_[:T]])
        mats.append(np.exp(np.quantile(tp.astype(np.float32), q, axis=0)))
    mat = np.stack(mats)
    k = np.argmin(mat, axis=0)
    return np.array(names)[k], mat[k, np.arange(mat.shape[1])]


# ----------------------------------------------------------------------------
# validate
# ----------------------------------------------------------------------------

def load_v5():
    df = pd.read_csv(os.path.join(BASE, "dataset_pathA_v5_dual_oracle.csv"))
    return df[df["best_N_tol6"] > 0].reset_index(drop=True)


def cmd_validate(df):
    rng = np.random.default_rng(20261026)
    out = []
    for fam in FAMS:
        sub = df[df["model"] == fam].iloc[rng.choice((df["model"] == fam).sum(), 150, replace=False)]
        bt = Batch(sub)
        ones = [One(r) for _, r in sub.iterrows()]
        # batch pricer vs cos_put_price
        worst = 0.0
        for f in ("none", "exp_p6", "vandeven_p4", "exp_p12"):
            for N in (24, 96, 512, 1536, 4096):
                pb = bt.price(f, N)
                ps = np.array([o.cos(f, N) for o in ones])
                both = np.isfinite(pb) & np.isfinite(ps)
                assert (np.isfinite(pb) == np.isfinite(ps)).all()
                worst = max(worst, float(np.abs(pb[both] - ps[both]).max()))
        out.append({"check": f"batch COS vs cos_put_price, {fam}", "max_abs_diff": worst})
        # batch feature vs alg_order
        fb = bt.feature()
        fs = np.array([o.feature() for o in ones])
        out.append({"check": f"batch cf_alg_order vs alg_order, {fam}",
                    "max_abs_diff": float(np.abs(fb - fs).max())})
        # dataset column
        out.append({"check": f"batch cf_alg_order vs dataset column, {fam}",
                    "max_abs_diff": float(np.abs(fb - sub["cf_alg_order"].to_numpy()).max())})
        # adaptive: single independent, single reuse, batch independent, batch reuse agree
        for f in ("none", "exp_p6"):
            for delta in (1e-6, 1e-7):
                si = [o.adaptive_independent(f, delta) for o in ones]
                sr = [o.adaptive_reuse(f, delta) for o in ones]
                bi = adaptive_batch(bt, f, delta, reuse=False)
                br = adaptive_batch(bt, f, delta, reuse=True)
                lv = np.array([x[1] for x in si])
                assert (lv == np.array([x[1] for x in sr])).all(), "reuse stops at a different level"
                assert (lv == bi[1]).all() and (lv == br[1]).all(), "batch stops at a different level"
                pi = np.array([x[0] for x in si])
                d = max(float(np.abs(pi - np.array([x[0] for x in sr])).max()),
                        float(np.abs(pi - bi[0]).max()), float(np.abs(pi - br[0]).max()))
                out.append({"check": f"adaptive {f} delta={delta:g}: 4 implementations, {fam}",
                            "max_abs_diff": d})
    # tree_.predict vs estimator.predict
    X = df[FEATS].to_numpy()[:5000]
    y = np.log(df["none_N"].to_numpy()[:5000].clip(24))
    reg = RandomForestRegressor(n_estimators=25, random_state=7, n_jobs=1).fit(X, y)
    a = predict_rule({"none": reg}, ["none"], X[:500], 25, mode="tree_")[1]
    b = predict_rule({"none": reg}, ["none"], X[:500], 25, mode="estimator")[1]
    out.append({"check": "tree_.predict vs estimator.predict (N after quantile)",
                "max_abs_diff": float(np.abs(a - b).max())})
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(BASE, "ml_review2_cost_validation.csv"), index=False)
    print(res.to_string(index=False))
    bad = res[res["max_abs_diff"] > 1e-10]
    assert bad.empty, f"validation failed:\n{bad}"
    print("all validation checks <= 1e-10")


# ----------------------------------------------------------------------------
# timing: component cost tables
# ----------------------------------------------------------------------------

CATALOGUES = {
    "C2": ["none", "exp_p6"],
    "C9": ["none", "fejer", "lanczos", "raised_cos", "exp_p2", "exp_p4", "exp_p6",
           "vandeven_p4", "erfclog_p4"],
    "CH": ["none", "exp_p6", "exp_p8", "exp_p12", "exp_p16"],
}
TREES = (25, 50, 100, 200)
TIMING_SEED = 20260513
TIMING_FOLD = "VG"           # forests used for prediction timing: held-out VG, seed 20260513


def _t(fn, reps=3):
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t) / reps


def fit_forests(df, rows, filters, seed, n_jobs=8, n_trees=200):
    X = df[FEATS].to_numpy()[rows]
    out = {}
    for f in filters:
        y = df[f"{f}_N"].to_numpy()[rows] if f"{f}_N" in df.columns else None
        if y is None:
            raise KeyError(f)
        m = y > 0
        if m.sum() < 100:                 # same rule as review2.fit_predict
            continue
        out[f] = RandomForestRegressor(n_estimators=n_trees, random_state=seed, n_jobs=n_jobs).fit(
            X[m], np.log(y[m].astype(float)))
        out[f].set_params(n_jobs=1)
    return out


def add_first_success_columns(df):
    """`<f>_N` for the high-order filters from the twelve-filter price grid."""
    z = np.load(os.path.join(BASE, "price_grid_v5_r2.npz"), allow_pickle=True)
    filters = [str(f) for f in z["filters"]]
    err = np.abs(z["prices"] - df["ref_price"].to_numpy()[:, None, None])
    ok = np.isfinite(err) & (err < 1e-6)
    lab = ok[:, :, :13]
    idx = np.where(lab.any(-1), lab.argmax(-1), -1)
    grid13 = np.array(G[:13])
    for f in HIGH_ORDER:
        i = filters.index(f)
        df[f"{f}_N"] = np.where(idx[:, i] >= 0, grid13[np.maximum(idx[:, i], 0)], -1)
    return df


def load_guard(label, limit=None):
    """Refuse to time on a busy machine. The limit can be raised with
    REVIEW2_LOAD_LIMIT; the load average is recorded next to every timing."""
    limit = float(os.environ.get("REVIEW2_LOAD_LIMIT", "2.0")) if limit is None else limit
    la = os.getloadavg()[0]
    print(f"[{label}] 1-min load average {la:.2f}", flush=True)
    if la > limit:
        sys.exit(f"machine is busy (load {la:.2f} > {limit}); timing refused")
    return la


def cmd_timing(df, n_single=60, n_batch=2000, reps=3):
    """Component tables. Batch COS is timed on 2,000-option batches: the batch
    pricer works in blocks of at most 4M series terms, so the cost per option
    does not depend on the batch size beyond that. Prediction is timed on
    10,000 rows. Median over `reps` repeats everywhere."""
    rng = np.random.default_rng(TIMING_SEED)
    rec = []
    la0 = load_guard("timing start")
    for fam in FAMS:
        pool = np.flatnonzero(df["model"].to_numpy() == fam)
        rows = rng.choice(pool, n_single, replace=False)
        ones = [One(df.iloc[i]) for i in rows]
        for f in ALL_FILTERS:
            for N in G:
                ts = [_t(lambda o=o: o.cos(f, N), reps) for o in ones]
                rec.append({"mode": "single", "component": "cos", "family": fam, "filter": f,
                            "N": N, "us": float(np.median(ts) * 1e6)})
        ts = [_t(lambda o=o: o.feature(), reps) for o in ones]
        rec.append({"mode": "single", "component": "feature", "family": fam, "us": float(np.median(ts) * 1e6)})
        for f in ("none", "exp_p6"):
            for lev in range(1, len(ADAPT_SEQ)):
                for impl, fn in (("independent", "adaptive_independent"), ("reuse", "adaptive_reuse")):
                    ts = [_t(lambda o=o: getattr(o, fn)(f, -1.0, max_level=lev), reps) for o in ones]
                    rec.append({"mode": "single", "component": f"adaptive_{impl}", "family": fam,
                                "filter": f, "level": lev, "N": ADAPT_SEQ[lev],
                                "us": float(np.median(ts) * 1e6)})
        # batch
        brows = rng.choice(pool, n_batch, replace=False)
        bt = Batch(df.iloc[brows])
        for f in ("none", "exp_p6"):
            for N in G:
                t = float(np.median([_t(lambda: bt.price(f, N), 1) for _ in range(reps)]))
                rec.append({"mode": "batch", "component": "cos", "family": fam, "filter": f,
                            "N": N, "us": float(t / n_batch * 1e6)})
        t = float(np.median([_t(lambda: bt.feature(), 1) for _ in range(reps)]))
        rec.append({"mode": "batch", "component": "feature", "family": fam, "us": float(t / n_batch * 1e6)})
        for f in ("none", "exp_p6"):
            for lev in range(1, len(ADAPT_SEQ)):
                for reuse in (False, True):
                    # forced to run to level `lev` for every option (delta < 0)
                    def run():
                        return adaptive_batch_forced(bt, f, lev, reuse)
                    t = float(np.median([_t(run, 1) for _ in range(reps)]))
                    rec.append({"mode": "batch", "component": "adaptive_" + ("reuse" if reuse else "independent"),
                                "family": fam, "filter": f, "level": lev, "N": ADAPT_SEQ[lev],
                                "us": float(t / n_batch * 1e6)})
        print(f"timing {fam} done", flush=True)
        pd.DataFrame(rec).to_csv(os.path.join(BASE, "ml_review2_timing.csv"), index=False)

    # forest prediction
    tr = np.flatnonzero(df["model"].to_numpy() != TIMING_FOLD)
    te = np.flatnonzero(df["model"].to_numpy() == TIMING_FOLD)
    forests = fit_forests(df, tr, ALL_FILTERS, TIMING_SEED)
    X = df[FEATS].to_numpy()[te]
    Xb = X[:10000]
    for cname, cat in CATALOGUES.items():
        for T in TREES:
            for mode in ("tree_", "estimator"):
                ts = [_t(lambda i=i: predict_rule(forests, cat, X[i:i + 1], T, mode), reps) for i in range(40)]
                rec.append({"mode": "single", "component": f"predict_{mode}", "catalogue": cname,
                            "trees": T, "us": float(np.median(ts) * 1e6)})
                t = float(np.median([_t(lambda: predict_rule(forests, cat, Xb, T, mode), 1) for _ in range(reps)]))
                rec.append({"mode": "batch", "component": f"predict_{mode}", "catalogue": cname,
                            "trees": T, "us": float(t / len(Xb) * 1e6)})
        print(f"prediction timing {cname} done", flush=True)
    out = pd.DataFrame(rec)
    out["load_start"], out["load_end"] = la0, os.getloadavg()[0]
    out.to_csv(os.path.join(BASE, "ml_review2_timing.csv"), index=False)
    show = out[(out["component"] != "cos") | out["N"].isin([24, 128, 512, 1024, 4096])]
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(show.round(2).to_string(index=False))


def adaptive_batch_forced(bt: Batch, f, lev, reuse, chunk_rows=1000):
    """Adaptive doubling forced to run to level `lev` for every option."""
    for s in range(0, bt.n, chunk_rows):
        sb = bt.sub(np.arange(s, min(bt.n, s + chunk_rows)))
        store = run = None
        for k, N in enumerate(ADAPT_SEQ[: lev + 1]):
            if reuse:
                lo = 0 if k == 0 else ADAPT_SEQ[k - 1] + 1
                new = sb.terms(lo, N)
                if f == "none":
                    run = sb.disc * new.sum(1) if run is None else run + sb.disc * new.sum(1)
                else:
                    store = new if store is None else np.concatenate([store, new], axis=1)
                    _ = sb.disc * (store @ wvec(f, N))
            else:
                _ = sb.disc * (sb.terms(0, N) @ wvec(f, N))


def cmd_oneoff(df, n_rows=20, reps=1):
    """One-off costs, single thread: labels per training row, forest fits for
    every tree count, and the CAL-F calibration step."""
    from build_dataset import N_GRID, REF_FILTER, REF_L, REF_N
    from dual_oracle import dual_oracle_check
    from price_grid_r2 import row_prices
    la0 = load_guard("oneoff start")
    rng = np.random.default_rng(TIMING_SEED)
    rec = []
    path = os.path.join(BASE, "ml_review2_oneoff.csv")
    for fam in FAMS:
        pool = np.flatnonzero(df["model"].to_numpy() == fam)
        rows = rng.choice(pool, n_rows, replace=False)
        t_ref, t_lab, t_dual, t_grid = [], [], [], []
        for i in rows:
            o = One(df.iloc[i])
            t_ref.append(_t(lambda: cos_put_price(chf=o.chf, cumulants=o.cum, S0=o.S0, K=o.K, T=o.T, r=o.r,
                                                   N=REF_N, L=REF_L, filter_name=REF_FILTER), reps))
            t_lab.append(_t(lambda: [o.cos(f, N) for f in list(cos_filters.FILTER_REGISTRY)[:9] for N in N_GRID], reps))
            t_dual.append(_t(lambda: dual_oracle_check(o.chf, o.cum, S0=o.S0, K=o.K, T=o.T, r=o.r, q=0.0), reps))
            t_grid.append(_t(lambda: row_prices(df.iloc[i]), reps))
        for comp, ts in (("reference price (COS N=4096, L=12)", t_ref),
                         ("label sweep (9 filters x 13 N, cos_put_price)", t_lab),
                         ("dual-oracle check", t_dual),
                         ("price grid row (12 filters x 16 N)", t_grid)):
            rec.append({"component": comp, "family": fam, "seconds": float(np.median(ts))})
        print(f"label cost {fam} done", flush=True)
        pd.DataFrame(rec).to_csv(path, index=False)
    # forest fits, single thread: both training families of held-out VG, and
    # each single family (the CAL-F inner fits)
    tr = np.flatnonzero(df["model"].to_numpy() != TIMING_FOLD)
    sets = [("both", "CGMY+NIG", tr)] + [("inner", fam, np.flatnonzero(df["model"].to_numpy() == fam))
                                         for fam in ("CGMY", "NIG")]
    for kind, fam, rows in sets:
        for f in ALL_FILTERS:
            trees = TREES if f in CATALOGUES["C2"] else (200,)
            if kind == "inner" and f not in CATALOGUES["C2"]:
                continue
            for T in trees:
                t = _t(lambda: fit_forests(df, rows, [f], TIMING_SEED, n_jobs=1, n_trees=T), 1)
                rec.append({"component": f"forest fit, {kind}", "family": fam, "filter": f, "trees": T,
                            "rows": int(len(rows)), "seconds": t})
                print(f"fit {kind} {fam} {f} T={T}: {t:.1f}s", flush=True)
                pd.DataFrame(rec).to_csv(path, index=False)
    # CAL-F calibration step for C2: predict each training family with the
    # forest of the other, then the margin search on the grid
    import review2 as R2
    data = R2.load_v5()
    rA = np.flatnonzero(data.model == "CGMY")
    rB = np.flatnonzero(data.model == "NIG")
    inner = {"CGMY": fit_forests(df, rA, CATALOGUES["C2"], TIMING_SEED, n_jobs=8),
             "NIG": fit_forests(df, rB, CATALOGUES["C2"], TIMING_SEED, n_jobs=8)}
    X = df[FEATS].to_numpy()
    for T in TREES:
        def calib():
            fa, na = predict_rule(inner["CGMY"], CATALOGUES["C2"], X[rB], T)
            fb, nb = predict_rule(inner["NIG"], CATALOGUES["C2"], X[rA], T)
            R2.calibrate(data, np.concatenate([rB, rA]), np.concatenate([fa, fb]), np.concatenate([na, nb]))
        t = _t(calib, 1)
        rec.append({"component": "CAL-F calibration (predict both training families + margin search)",
                    "family": "CGMY+NIG", "filter": "C2", "trees": T, "rows": int(len(rA) + len(rB)),
                    "seconds": t})
        print(f"calibration T={T}: {t:.1f}s", flush=True)
    out = pd.DataFrame(rec)
    out["load_start"], out["load_end"] = la0, os.getloadavg()[0]
    out.to_csv(path, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate", "timing", "oneoff"])
    args = ap.parse_args()
    t0 = time.time()
    df = load_v5()
    if args.cmd == "validate":
        cmd_validate(df)
    elif args.cmd == "timing":
        cmd_timing(add_first_success_columns(df))
    elif args.cmd == "oneoff":
        cmd_oneoff(add_first_success_columns(df))
    print(f"Done in {time.time() - t0:.0f}s")
    sys.exit(0)
