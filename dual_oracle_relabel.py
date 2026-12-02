"""Create a dual-oracle-labelled replacement for a Path-A dataset.

This consumes the original candidate-price dataset and a completed audit from
``dual_oracle_audit.py``.  It retains only accepted rows, promotes the adaptive
Fourier price to ``ref_price``, records every audit diagnostic, and recomputes
the filter/N labels against that independent reference.

Example:
  .venv/bin/python dual_oracle_relabel.py \
      --dataset dataset_pathA_v2_qmc.csv \
      --audit dual_oracle_pathA_v2_full_audit.csv \
      --out dataset_pathA_v3_dual_oracle.csv

The input dataset is never modified.  Downstream ML scripts should use the v3
file only after the new headline tables have been regenerated.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import pandas as pd

from build_dataset import FILTERS, L_FIXED, N_GRID, TOL, TOL_GRID
from cos_filters import cos_put_price
from dual_oracle_audit import make_chf_cumulants


def relabel_row(row: pd.Series, reference: float) -> dict[str, str | int | float]:
    """Recompute every stored label using ``reference`` as the true price."""
    chf, cumulants = make_chf_cumulants(row)
    prices_by_filter: dict[str, list[float]] = {}
    for filter_name in FILTERS:
        prices: list[float] = []
        for N in N_GRID:
            try:
                price = cos_put_price(
                    chf=chf, cumulants=cumulants,
                    S0=float(row["S0"]), K=float(row["K"]),
                    T=float(row["T"]), r=float(row["r"]), q=float(row["q"]),
                    N=N, L=L_FIXED, filter_name=filter_name,
                )
            except Exception:
                price = float("nan")
            prices.append(float(price))
        prices_by_filter[filter_name] = prices

    def smallest(filter_name: str, tolerance: float) -> int:
        for N, price in zip(N_GRID, prices_by_filter[filter_name]):
            if math.isfinite(price) and abs(price - reference) < tolerance:
                return N
        return -1

    labelled: dict[str, str | int | float] = {}
    for filter_name in FILTERS:
        labelled[f"{filter_name}_N"] = smallest(filter_name, TOL)

    def best_at(tolerance: float) -> tuple[str, int]:
        # Filter order is intentionally identical to build_dataset.py so ties
        # receive precisely the same deterministic treatment as the old data.
        winner_name, winner_N = "none", -1
        for filter_name in FILTERS:
            N = smallest(filter_name, tolerance)
            if N >= 0 and (winner_N < 0 or N < winner_N):
                winner_name, winner_N = filter_name, N
        return winner_name, winner_N

    headline_filter, headline_N = best_at(TOL)
    if headline_N < 0:
        raise ValueError("no candidate filter/N pair reaches the headline tolerance")
    labelled.update({
        "best_filter": headline_filter,
        "best_N": headline_N,
        "best_L": L_FIXED,
    })
    for tolerance in TOL_GRID:
        suffix = f"tol{int(round(-math.log10(tolerance)))}"
        filter_name, N = best_at(tolerance)
        labelled[f"best_filter_{suffix}"] = filter_name
        labelled[f"best_N_{suffix}"] = N
    return labelled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset_pathA_v2_qmc.csv")
    parser.add_argument("--audit", default="dual_oracle_pathA_v2_full_audit.csv")
    parser.add_argument("--out", default="dataset_pathA_v3_dual_oracle.csv")
    parser.add_argument("--progress-every", type=int, default=250)
    args = parser.parse_args()

    source = pd.read_csv(args.dataset)
    audit = pd.read_csv(args.audit)
    required = {"source_index", "accepted", "fourier_price"}
    missing = required.difference(audit.columns)
    if missing:
        raise ValueError(f"audit lacks required columns: {sorted(missing)}")
    if audit.source_index.duplicated().any():
        raise ValueError("audit has duplicate source indices")
    if set(audit.source_index) != set(range(len(source))):
        raise ValueError("audit does not cover every source row")

    audit = audit.set_index("source_index").loc[source.index]
    accepted = audit["accepted"].astype(bool)
    work = source.loc[accepted].copy()
    accepted_audit = audit.loc[accepted].copy()
    print(f"Relabelling {len(work)} accepted rows; excluding {(~accepted).sum()} audit failures.")

    audit_columns = [
        "cos_price", "fourier_price", "cos_n_delta", "cos_l_delta",
        "fourier_tail_delta", "oracle_disagreement", "cos_stable",
        "fourier_stable", "agreement_ok", "integration_warnings",
        "cos_N", "cos_L", "fourier_u_max", "fourier_alpha",
    ]
    for column in audit_columns:
        work[f"oracle_{column}"] = accepted_audit[column].to_numpy()
    work.insert(work.columns.get_loc("ref_price") + 1, "legacy_ref_price", work["ref_price"])
    work["ref_price"] = accepted_audit["fourier_price"].to_numpy()

    relabelled: list[dict[str, str | int | float]] = []
    unreachable: list[int] = []
    started = time.monotonic()
    for count, (idx, row) in enumerate(work.iterrows(), start=1):
        try:
            relabelled.append(relabel_row(row, float(row["ref_price"])))
        except ValueError:
            # No (filter, N) pair in the grid reaches the headline tolerance
            # against the independent reference: the row fails label
            # eligibility, exactly like an audit rejection.
            unreachable.append(idx)
            relabelled.append(None)
        if args.progress_every and count % args.progress_every == 0:
            print(f"  {count}/{len(work)} rows  elapsed={time.monotonic() - started:.1f}s")
    if unreachable:
        pd.DataFrame({"source_index": unreachable}).to_csv(
            Path(args.out).with_suffix(".unreachable.csv"), index=False)
        keep = [r is not None for r in relabelled]
        work = work.loc[keep].copy()
        relabelled = [r for r in relabelled if r is not None]
        print(f"Excluded {len(unreachable)} rows with no headline-tolerance label "
              f"under the dual-oracle reference (indices in "
              f"{Path(args.out).with_suffix('.unreachable.csv')}).")

    labels = pd.DataFrame(relabelled, index=work.index)
    old_headline_filter = work["best_filter"].copy()
    old_headline_N = work["best_N"].copy()
    for column in labels.columns:
        work[column] = labels[column]
    work["label_changed_tol6"] = (
        (work["best_filter"] != old_headline_filter) |
        (work["best_N"] != old_headline_N)
    )
    out = Path(args.out)
    work.to_csv(out, index=False)

    print(f"\nWrote {len(work)} relabelled rows to {out} in {time.monotonic() - started:.1f}s")
    summary = work.groupby("model").agg(
        n=("model", "size"),
        label_changed_tol6=("label_changed_tol6", "sum"),
        label_changed_pct=("label_changed_tol6", "mean"),
    )
    # The reference-gap column is calculated after grouping so it remains
    # explicit and cannot accidentally use a candidate COS price.
    summary["median_legacy_reference_gap"] = work.groupby("model").apply(
        lambda g: (g["legacy_ref_price"] - g["ref_price"]).abs().median(),
        include_groups=False,
    )
    print("\nHeadline-label changes after replacing the reference price:")
    print(summary.to_string(float_format=lambda x: f"{x:.3e}"))


if __name__ == "__main__":
    main()
