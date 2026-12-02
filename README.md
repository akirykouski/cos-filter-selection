# Machine Learning for Spectral-Filter Selection in the COS Method under Lévy Models

Code, data and results for the bachelor thesis of the same title. Appendix A of the thesis maps every reported result to the script that produced it, the file that stores it and the block of `verify_numbers.py` that checks it. The file names below are the ones used there.

## Setup

Python 3.14 with the exact package versions in `requirements.txt`:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Checking the reported numbers

```
.venv/bin/python verify_numbers.py
```

The script recomputes every headline number of the thesis from the CSV files in this repository (694 checks, blocks A to X) and exits with code 0 when all of them pass. It runs in a few minutes and needs no other input.

The unit tests run with `python test_sanity.py`, `python test_junike.py`, `python test_dual_oracle.py` and `python test_put_coeffs.py`.

## Main files

| Purpose | Files |
|---|---|
| COS method and spectral filters | `cos_filters.py`, `junike_bounds.py`, `reproduce_ruijter.py` |
| Data sets | `build_dataset.py`, `dual_oracle.py`, `dual_oracle_audit_mp.py`, `dual_oracle_relabel.py`, `prep_v5_features.py`, `dataset_*.csv` |
| Random-forest selection and evaluation | `pathA_evaluate.py`, `pathA_h1prime.py`, `pathA_h1prime_lowmem.py`, `pathA_E2_verify.py`, `pathA_E3_probe.py`, `pathA_meixner_probe.py` |
| Price grids, costs and the final test | `price_grid.py`, `price_grid_r2.py`, `pathA_review_checks.py`, `review2.py`, `review2_eval.py`, `review2_costs.py`, `review2_fresh_build.sh` |
| Frozen protocol of the final test | `review2_frozen_config.json`, `protocol_review2.md`, `fresh_r2_sha256.txt` |
| Results and figures | `ml_*.csv` (results), the four figures of the thesis (`fig*.png`) and the scripts that draw them (`make_fig_*.py`, `reproduce_ruijter.py`) |

The price grids (`*.npz`, up to 90 MB) are not stored. `price_grid.py` and `price_grid_r2.py` rebuild them from the data sets.

## Order of computation

1. `build_dataset.py` draws the options and labels them (seeds 20260513, 20260828, 20260829 and 20261026).
2. `dual_oracle_audit_mp.py` and `dual_oracle_relabel.py` check every reference price against a second pricer and correct the labels.
3. `prep_v5_features.py` adds the features used by the selection models.
4. `price_grid.py` prices every filter and grid size for the main data set.
5. `review2_fresh_build.sh` builds the fresh test set and its price grid with `price_grid_r2.py`.

Results were produced on macOS on Apple silicon. Appendix A of the thesis reports the check on Linux and the small differences it shows.

## License

The code is released under the MIT license (see `LICENSE`).
