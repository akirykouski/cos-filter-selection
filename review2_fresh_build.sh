#!/bin/sh
# Fresh untouched set F for the second supervisor review (protocol_review2.md, Section 2).
# Same generator and gates as v4/v5, new Sobol seed 20261026, 5,000 draws per family.
set -e
PY=.venv/bin/python
echo "== build $(date)"
$PY -u build_dataset.py --qmc --n-per-model 5000 --seed 20261026 --out dataset_fresh_r2_base.csv
echo "== dual-oracle audit $(date)"
$PY -u dual_oracle_audit_mp.py --dataset dataset_fresh_r2_base.csv --out dual_oracle_fresh_r2_audit.csv --workers 7
echo "== relabel $(date)"
$PY -u dual_oracle_relabel.py --dataset dataset_fresh_r2_base.csv --audit dual_oracle_fresh_r2_audit.csv --out dataset_fresh_r2_dual_oracle.csv
echo "== features $(date)"
$PY -u prep_v5_features.py --infile dataset_fresh_r2_dual_oracle.csv --out dataset_fresh_r2.csv
echo "== price grid $(date)"
$PY -u price_grid_r2.py --csv dataset_fresh_r2.csv --out price_grid_fresh_r2.npz
echo "== DONE $(date)"
