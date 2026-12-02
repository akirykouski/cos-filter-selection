"""ML selector for (filter, L, N) on the multi-model COS dataset.

Two formulations:
  * 1-step: predict (filter, N) jointly (filter is the dominant choice).
  * 2-step: classify filter, then regress N | filter.

Models: DT, RF, NN.
Baselines:
  * always 'no filter' with median N
  * oracle (true best)
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from cos_filters import FILTER_REGISTRY


FEATURE_COLS = [
    "T", "K", "moneyness", "r",
    "decay_exponent", "decay_exponent2",
]
MODEL_DUMMY_COLS = ["model_VG", "model_CGMY", "model_NIG"]


def prepare(df: pd.DataFrame, label_filter="best_filter", label_N="best_N"):
    df = df.copy()
    for m in ("VG", "CGMY", "NIG"):
        df[f"model_{m}"] = (df["model"] == m).astype(int)
    extra_cols = []
    for col in ("vg_sigma", "vg_nu", "vg_theta",
                "cgmy_C", "cgmy_G", "cgmy_M", "cgmy_Y",
                "nig_alpha", "nig_beta", "nig_delta"):
        if col in df.columns:
            df[col] = df[col].fillna(0.0)
            extra_cols.append(col)
    feats = FEATURE_COLS + MODEL_DUMMY_COLS + extra_cols
    # Drop rows where the chosen label has missing N (-1)
    df = df[df[label_N] > 0].reset_index(drop=True)
    X = df[feats].to_numpy()
    y_filter = df[label_filter].to_numpy()
    y_N = df[label_N].to_numpy()
    return X, y_filter, y_N, feats, df


def merge_rare(y, threshold=10, fallback="none"):
    """Replace classes with fewer than `threshold` samples by `fallback`."""
    s = pd.Series(y)
    counts = s.value_counts()
    rare = counts[counts < threshold].index
    return s.where(~s.isin(rare), fallback).to_numpy(), rare.tolist()


def evaluate(name, y_filter_pred, y_N_pred, y_filter_true, y_N_true, ref_prices,
             chf_cum_factory, S0, K, T_arr, r_arr, tol,
             L_pred=None, err_collector=None):
    """Compute classification accuracy, MAE on N, and within-tol price fraction.

    L_pred is an optional per-sample truncation multiplier (default L=10).
    err_collector, if provided, is a dict {method_name: array(n_test)} that
    gets populated with per-sample errors for boxplot use.
    """
    from cos_filters import cos_put_price

    filter_acc = float((y_filter_pred == y_filter_true).mean())
    n_mae = float(np.mean(np.abs(y_N_pred - y_N_true)))

    within = 0
    err_list = []
    for i in range(len(y_filter_pred)):
        chf, cum = chf_cum_factory(i)
        try:
            price = cos_put_price(
                chf=chf, cumulants=cum,
                S0=float(S0[i]), K=float(K[i]),
                T=float(T_arr[i]), r=float(r_arr[i]),
                N=int(max(8, y_N_pred[i])),
                L=float(L_pred[i]) if L_pred is not None else 10.0,
                filter_name=str(y_filter_pred[i]),
            )
            err = abs(price - ref_prices[i])
        except Exception:
            err = float("inf")
        err_list.append(err)
        if err < tol:
            within += 1
    within_frac = within / len(y_filter_pred)
    if err_collector is not None:
        err_collector[name] = np.array(err_list)
    return {
        "method": name,
        "filter_acc": filter_acc,
        "N_MAE": n_mae,
        "within_tol_frac": within_frac,
        "mean_N": float(np.mean(y_N_pred)),
        "median_err": float(np.median(err_list)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset_multimodel.csv")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--label-suffix", default="",
                    help='Use best_filter_tol{N} / best_N_tol{N} columns (e.g. "tol4")')
    ap.add_argument("--seed", type=int, default=20260509)
    ap.add_argument("--out-prefix", default="ml")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    suf = f"_{args.label_suffix}" if args.label_suffix else ""
    X, y_filter, y_N, feats, df_full = prepare(df,
        label_filter=f"best_filter{suf}", label_N=f"best_N{suf}")
    y_filter, rare_classes = merge_rare(y_filter, threshold=10, fallback="none")
    if rare_classes:
        print(f"Merged rare classes into 'none': {rare_classes}")

    Xtr, Xte, yf_tr, yf_te, yn_tr, yn_te, idx_tr, idx_te = train_test_split(
        X, y_filter, y_N, np.arange(len(df_full)),
        test_size=0.25, stratify=y_filter, random_state=args.seed,
    )

    df_te = df_full.iloc[idx_te].reset_index(drop=True)
    ref_prices = df_te["ref_price"].to_numpy()

    def factory(i):
        from cos_filters import (
            VGParams, CGMYParams, NIGParams,
            vg_chf, vg_cumulants, cgmy_chf, cgmy_cumulants, nig_chf, nig_cumulants,
        )
        row = df_te.iloc[i]
        m = row["model"]
        T_, r_, q_ = float(row["T"]), float(row["r"]), 0.0
        if m == "VG":
            p = VGParams(sigma=float(row["vg_sigma"]), nu=float(row["vg_nu"]), theta=float(row["vg_theta"]))
            return (lambda u: vg_chf(u, T_, p, r_, q_)), vg_cumulants(T_, p, r_, q_)
        if m == "CGMY":
            p = CGMYParams(C=float(row["cgmy_C"]), G=float(row["cgmy_G"]),
                           M=float(row["cgmy_M"]), Y=float(row["cgmy_Y"]))
            return (lambda u: cgmy_chf(u, T_, p, r_, q_)), cgmy_cumulants(T_, p, r_, q_)
        if m == "NIG":
            p = NIGParams(alpha=float(row["nig_alpha"]), beta=float(row["nig_beta"]),
                          delta=float(row["nig_delta"]))
            return (lambda u: nig_chf(u, T_, p, r_, q_)), nig_cumulants(T_, p, r_, q_)
        raise ValueError(m)

    S0_te = df_te["S0"].to_numpy()
    K_te  = df_te["K"].to_numpy()
    T_te  = df_te["T"].to_numpy()
    r_te  = df_te["r"].to_numpy()

    # Standardize for NN
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

    results = []
    err_by_method = {}

    # Baseline: always 'none' + median(N|none) on training
    median_N_none = int(np.median(yn_tr[yf_tr == "none"])) if (yf_tr == "none").any() else int(np.median(yn_tr))
    yf_pred = np.array(["none"] * len(yf_te))
    yn_pred = np.full(len(yn_te), median_N_none, dtype=int)
    results.append(evaluate("Baseline (none + median N)",
                            yf_pred, yn_pred, yf_te, yn_te, ref_prices,
                            factory, S0_te, K_te, T_te, r_te, args.tol,
                            err_collector=err_by_method))

    # Oracle
    results.append(evaluate("Oracle", yf_te, yn_te, yf_te, yn_te, ref_prices,
                            factory, S0_te, K_te, T_te, r_te, args.tol,
                            err_collector=err_by_method))

    # Junike (2024) analytic L/N — no filter, error-controlled
    from junike_bounds import junike_LN_for_model
    from cos_filters import VGParams, CGMYParams, NIGParams
    junike_filter, junike_N_arr, junike_L_arr = [], [], []
    for i in range(len(yf_te)):
        row = df_te.iloc[i]
        m = row["model"]
        T_, r_ = float(row["T"]), float(row["r"])
        K_ = float(row["K"])
        if m == "VG":
            params = VGParams(sigma=float(row["vg_sigma"]), nu=float(row["vg_nu"]), theta=float(row["vg_theta"]))
        elif m == "CGMY":
            params = CGMYParams(C=float(row["cgmy_C"]), G=float(row["cgmy_G"]),
                                M=float(row["cgmy_M"]), Y=float(row["cgmy_Y"]))
        else:
            params = NIGParams(alpha=float(row["nig_alpha"]), beta=float(row["nig_beta"]),
                               delta=float(row["nig_delta"]))
        try:
            L_half, N_J, _, _ = junike_LN_for_model(m, params,
                                                   K=K_, T=T_, r=r_, eps=args.tol)
            # Convert Junike half-width to F-O L multiplier
            chf, cum = factory(i)
            _, c2, c4 = cum
            fo_scale = math.sqrt(abs(c2) + math.sqrt(abs(c4)))
            L_param = L_half / fo_scale if fo_scale > 0 else 10.0
        except Exception:
            N_J, L_param = 256, 10.0
        junike_filter.append("none")
        junike_N_arr.append(int(np.clip(N_J, 8, 8192)))
        junike_L_arr.append(L_param)
    junike_filter = np.array(junike_filter)
    junike_N_arr = np.array(junike_N_arr)
    junike_L_arr = np.array(junike_L_arr)
    results.append(evaluate("Junike (analytic L,N)",
                            junike_filter, junike_N_arr, yf_te, yn_te, ref_prices,
                            factory, S0_te, K_te, T_te, r_te, args.tol,
                            L_pred=junike_L_arr, err_collector=err_by_method))

    # 1-step: filter classifier + N regressor (independent), per algorithm family
    classifiers = {
        "DT": DecisionTreeClassifier(max_depth=12, random_state=args.seed),
        "RF": RandomForestClassifier(n_estimators=400, max_depth=None,
                                     n_jobs=-1, random_state=args.seed),
        "NN": MLPClassifier(hidden_layer_sizes=(64, 32),
                            max_iter=2000, random_state=args.seed),
    }
    regressors = {
        "DT": DecisionTreeRegressor(max_depth=12, random_state=args.seed),
        "RF": RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=args.seed),
        "NN": MLPRegressor(hidden_layer_sizes=(64, 32),
                           max_iter=2000, random_state=args.seed),
    }
    for name in ("DT", "RF", "NN"):
        clf = classifiers[name]
        reg = regressors[name]
        Xtr_use, Xte_use = (Xtr_s, Xte_s) if name == "NN" else (Xtr, Xte)
        clf.fit(Xtr_use, yf_tr)
        reg.fit(Xtr_use, np.log(yn_tr.astype(float)))  # log-N regression
        yf_pred = clf.predict(Xte_use)
        yn_pred = np.clip(np.exp(reg.predict(Xte_use)).round().astype(int), 8, 4096)
        results.append(evaluate(f"{name} 1-step",
                                yf_pred, yn_pred, yf_te, yn_te, ref_prices,
                                factory, S0_te, K_te, T_te, r_te, args.tol,
                                err_collector=err_by_method))

    # 2-step: classifier first, then per-filter N regressor
    for name in ("DT", "RF", "NN"):
        clf = classifiers[name]
        Xtr_use, Xte_use = (Xtr_s, Xte_s) if name == "NN" else (Xtr, Xte)
        # classifier already fit above; train one regressor per filter class
        per_filter_reg = {}
        for cls in np.unique(yf_tr):
            mask = yf_tr == cls
            if mask.sum() < 5:
                # fallback to global regressor
                r = regressors[name].__class__(**regressors[name].get_params())
                r.fit(Xtr_use, np.log(yn_tr.astype(float)))
                per_filter_reg[cls] = r
                continue
            r = regressors[name].__class__(**regressors[name].get_params())
            r.fit(Xtr_use[mask], np.log(yn_tr[mask].astype(float)))
            per_filter_reg[cls] = r

        yf_pred = clf.predict(Xte_use)
        yn_pred = np.zeros(len(yf_pred), dtype=int)
        for cls, reg_ in per_filter_reg.items():
            mask = yf_pred == cls
            if mask.any():
                yn_pred[mask] = np.clip(np.exp(reg_.predict(Xte_use[mask])).round().astype(int), 8, 4096)
        results.append(evaluate(f"{name} 2-step",
                                yf_pred, yn_pred, yf_te, yn_te, ref_prices,
                                factory, S0_te, K_te, T_te, r_te, args.tol,
                                err_collector=err_by_method))

    res_df = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print(f"Results @ tol={args.tol:.0e}, n_train={len(Xtr)}, n_test={len(Xte)}")
    print("=" * 60)
    print(res_df.to_string(index=False))
    res_df.to_csv(f"{args.out_prefix}_results.csv", index=False)

    # Mean N comparison (efficiency story)
    print(f"\nMean N: ML(RF)={res_df.loc[res_df['method']=='RF 1-step','mean_N'].iloc[0]:.0f}  "
          f"Junike={res_df.loc[res_df['method']=='Junike (analytic L,N)','mean_N'].iloc[0]:.0f}  "
          f"Oracle={res_df.loc[res_df['method']=='Oracle','mean_N'].iloc[0]:.0f}")

    # Feature importance from RF classifier
    rf = classifiers["RF"]
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values(ascending=False)
    print("\nRF filter-classifier feature importance:")
    print(imp.to_string())
    imp.to_csv(f"{args.out_prefix}_rf_feature_importance.csv", header=["importance"])

    # ---- Figures ----
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

    # Confusion matrix for RF 1-step
    rf_pred = classifiers["RF"].predict(Xte)
    labels = sorted(set(yf_tr))
    cm = confusion_matrix(yf_te, rf_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    plt.title(f"RF filter classifier @ tol={args.tol:.0e}")
    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}_confusion_matrix.png", dpi=130)
    plt.close()
    print(f"Wrote {args.out_prefix}_confusion_matrix.png")

    # Boxplot of per-sample price errors (log scale)
    plot_methods = ["Junike (analytic L,N)", "Baseline (none + median N)",
                    "DT 1-step", "RF 1-step", "NN 1-step", "Oracle"]
    data = []
    labels_plot = []
    for m in plot_methods:
        if m in err_by_method:
            errs = err_by_method[m]
            errs = np.where(errs > 1e-16, errs, 1e-16)
            data.append(np.log10(errs))
            labels_plot.append(m)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot(data, labels=labels_plot, showfliers=True)
    ax.axhline(np.log10(args.tol), color="red", linestyle="--",
               label=f"tol = {args.tol:.0e}")
    ax.set_ylabel("log10 |price - reference|")
    ax.set_title("Per-sample COS pricing error on test set")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}_error_boxplot.png", dpi=130)
    plt.close()
    print(f"Wrote {args.out_prefix}_error_boxplot.png")

    # Feature importance bar plot
    fig, ax = plt.subplots(figsize=(8, 5))
    imp.head(12).iloc[::-1].plot(kind="barh", ax=ax)
    ax.set_xlabel("RF importance")
    ax.set_title(f"Top features driving filter choice (tol={args.tol:.0e})")
    plt.tight_layout()
    plt.savefig(f"{args.out_prefix}_feature_importance.png", dpi=130)
    plt.close()
    print(f"Wrote {args.out_prefix}_feature_importance.png")


if __name__ == "__main__":
    main()
