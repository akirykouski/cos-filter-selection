"""Run the dual-oracle eligibility gate on Path-A rows.

Examples:
  # Fast, deterministic 15-row audit (five rows per family)
  .venv/bin/python dual_oracle_audit.py

  # Full 14,782-row audit; writes one row of diagnostics per input row
  .venv/bin/python dual_oracle_audit.py --all --out dual_oracle_pathA_v3.csv

The script deliberately does not overwrite the existing Path-A dataset.  A
future dataset build should retain only ``accepted == True`` rows and replace
``ref_price`` with ``fourier_price`` before re-labelling filter/N choices.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from cos_filters import (
    CGMYParams, NIGParams, VGParams,
    cgmy_chf, cgmy_cumulants, nig_chf, nig_cumulants, vg_chf, vg_cumulants,
)
from dual_oracle import dual_oracle_check


def make_chf_cumulants(row: pd.Series):
    model = str(row["model"])
    T, r, q = float(row["T"]), float(row["r"]), float(row["q"])
    if model == "VG":
        params = VGParams(float(row["vg_sigma"]), float(row["vg_nu"]), float(row["vg_theta"]))
        return lambda u: vg_chf(u, T, params, r, q), vg_cumulants(T, params, r, q)
    if model == "CGMY":
        params = CGMYParams(float(row["cgmy_C"]), float(row["cgmy_G"]), float(row["cgmy_M"]), float(row["cgmy_Y"]))
        return lambda u: cgmy_chf(u, T, params, r, q), cgmy_cumulants(T, params, r, q)
    if model == "NIG":
        params = NIGParams(float(row["nig_alpha"]), float(row["nig_beta"]), float(row["nig_delta"]))
        return lambda u: nig_chf(u, T, params, r, q), nig_cumulants(T, params, r, q)
    raise ValueError(f"unknown model: {model}")


def stratified_even_sample(df: pd.DataFrame, n_per_model: int) -> pd.DataFrame:
    parts = []
    for model in ("VG", "CGMY", "NIG"):
        sub = df[df["model"] == model]
        if sub.empty:
            continue
        positions = np.linspace(0, len(sub) - 1, min(n_per_model, len(sub)), dtype=int)
        parts.append(sub.iloc[positions])
    return pd.concat(parts).copy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset_pathA_v2_qmc.csv")
    parser.add_argument("--out", default="dual_oracle_audit.csv")
    parser.add_argument("--n-per-model", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="audit every dataset row")
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--quiet", action="store_true", help="suppress per-row progress")
    args = parser.parse_args()

    source = pd.read_csv(args.dataset)
    audit_rows = source.copy() if args.all else stratified_even_sample(source, args.n_per_model)
    print(f"Auditing {len(audit_rows)} rows from {args.dataset} at tolerance {args.tol:.0e}.")
    results: list[dict] = []
    started = time.monotonic()
    for completed, (index, row) in enumerate(audit_rows.iterrows(), start=1):
        chf, cumulants = make_chf_cumulants(row)
        try:
            check = dual_oracle_check(
                chf, cumulants,
                S0=float(row["S0"]), K=float(row["K"]), T=float(row["T"]),
                r=float(row["r"]), q=float(row["q"]), tol=args.tol,
            )
            record = check.to_dict()
            record["error"] = ""
        except Exception as exc:  # preserve failures as rejected audit records
            record = {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
        record.update({
            "source_index": int(index),
            "model": str(row["model"]),
            "legacy_ref_price": float(row["ref_price"]),
        })
        if "fourier_price" in record:
            record["legacy_vs_fourier"] = abs(record["legacy_ref_price"] - record["fourier_price"])
        results.append(record)
        if not args.quiet:
            print(
                f"[{completed:>4}/{len(audit_rows)}] {record['model']:<4} "
                f"accepted={record['accepted']} "
                f"disagreement={record.get('oracle_disagreement', float('nan')):.3e} "
                f"error={record['error']}"
            )

    out = Path(args.out)
    result_df = pd.DataFrame(results)
    result_df.to_csv(out, index=False)
    elapsed = time.monotonic() - started
    print(f"\nWrote {len(result_df)} audit rows to {out} in {elapsed:.1f}s")
    summary = result_df.groupby("model", dropna=False).agg(
        n=("accepted", "size"),
        accepted=("accepted", "mean"),
        median_disagreement=("oracle_disagreement", "median"),
        max_disagreement=("oracle_disagreement", "max"),
        median_legacy_vs_fourier=("legacy_vs_fourier", "median"),
        max_legacy_vs_fourier=("legacy_vs_fourier", "max"),
    )
    print("\nPer-family summary (accepted is a fraction):")
    print(summary.to_string(float_format=lambda x: f"{x:.3e}"))
    print(f"\nOverall acceptance: {result_df['accepted'].mean():.1%}")


if __name__ == "__main__":
    main()
