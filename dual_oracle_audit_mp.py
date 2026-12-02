"""Multiprocess wrapper around the dual-oracle audit for large datasets.

Splits the dataset into row chunks, audits each chunk in a separate process
(same per-row logic as dual_oracle_audit.py --all), and concatenates the chunk
outputs into one audit CSV with the identical schema.

Usage:
  .venv/bin/python -u dual_oracle_audit_mp.py \
      --dataset dataset_pathA_v4_qmc30k.csv \
      --out dual_oracle_pathA_v4_full_audit.csv --workers 7
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import time

import pandas as pd

from dual_oracle import dual_oracle_check
from dual_oracle_audit import make_chf_cumulants


def audit_chunk(csv_path: str, start: int, stop: int, tol: float) -> list[dict]:
    chunk = pd.read_csv(csv_path, skiprows=range(1, start + 1), nrows=stop - start)
    results: list[dict] = []
    for offset, (_, row) in enumerate(chunk.iterrows()):
        try:
            check = dual_oracle_check(
                *make_chf_cumulants(row),
                S0=float(row["S0"]), K=float(row["K"]), T=float(row["T"]),
                r=float(row["r"]), q=float(row["q"]), tol=tol,
            )
            record = check.to_dict()
            record["error"] = ""
        except Exception as exc:
            record = {"accepted": False, "error": f"{type(exc).__name__}: {exc}"}
        record.update({
            "source_index": start + offset,
            "model": str(row["model"]),
            "legacy_ref_price": float(row["ref_price"]),
        })
        if "fourier_price" in record:
            record["legacy_vs_fourier"] = abs(record["legacy_ref_price"] - record["fourier_price"])
        results.append(record)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--chunk", type=int, default=1000)
    args = parser.parse_args()

    n_rows = len(pd.read_csv(args.dataset, usecols=["model"]))
    bounds = [(s, min(s + args.chunk, n_rows)) for s in range(0, n_rows, args.chunk)]
    print(f"Auditing {n_rows} rows in {len(bounds)} chunks on {args.workers} workers.")

    started = time.monotonic()
    all_results: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(audit_chunk, args.dataset, s, e, args.tol): (s, e)
                   for s, e in bounds}
        done = 0
        for fut in as_completed(futures):
            all_results.extend(fut.result())
            done += 1
            if done % 5 == 0 or done == len(bounds):
                print(f"  {done}/{len(bounds)} chunks  elapsed={time.monotonic() - started:.0f}s",
                      flush=True)

    result_df = pd.DataFrame(all_results).sort_values("source_index").reset_index(drop=True)
    result_df.to_csv(Path(args.out), index=False)
    print(f"\nWrote {len(result_df)} audit rows to {args.out} "
          f"in {time.monotonic() - started:.0f}s")
    summary = result_df.groupby("model", dropna=False).agg(
        n=("accepted", "size"),
        accepted=("accepted", "mean"),
        median_disagreement=("oracle_disagreement", "median"),
        median_legacy_vs_fourier=("legacy_vs_fourier", "median"),
    )
    print("\nPer-family summary (accepted is a fraction):")
    print(summary.to_string(float_format=lambda v: f"{v:.3e}"))


if __name__ == "__main__":
    main()
