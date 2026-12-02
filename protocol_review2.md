# Protocol for the second supervisor review (October 2026)

Written and committed on 2026-10-25, before any of the fresh data in Section 2 exists. Every choice below is fixed here. Results on the v5 dataset are exploratory, because v5 has already been examined during development. Only the evaluation of Section 9 on the fresh set F counts as the final assessment.

## 1. Questions

1. Can a multiplicative safety margin on the predicted N, calibrated on the training families only, make the learned rule reliable (target 99.5% within tolerance) on a held-out family?
2. How many trees per filter are needed, and how does the tree count change prediction cost and reliability?
3. Does the learned rule then reduce the total cost per option against fixed-N COS and adaptive COS at a comparable level of reliability, for one option at a time and for a batch?
4. Secondary: do higher-order exponential filters (p = 8, 12, 16) reduce the required N without loss of accuracy?

## 2. Data

- **Development data**: `dataset_pathA_v5_dual_oracle.csv`, 84,134 rows (VG 28,089, CGMY 27,976, NIG 28,069), dual-oracle reference prices. All fitting, calibration and configuration choices use v5 only.
- **Fresh untouched set F**: drawn after this protocol is committed, with the same generator and gates as v4/v5:
  1. `build_dataset.py --qmc --n-per-model 5000 --seed 20261026` (scrambled Sobol, a seed never used before);
  2. `dual_oracle_audit_mp.py` (the dual-oracle gate of thesis Section 3.7);
  3. `dual_oracle_relabel.py` (accepted rows only, dual-oracle reference promoted to `ref_price`, labels recomputed);
  4. `prep_v5_features.py` (adds `cf_alg_order`);
  5. the price grid of Section 4.
  No metric of any rule is computed on F until the configuration of Section 8 is frozen in a separate commit, which also records the SHA-256 of the F files.

## 3. Revised learned rule R(C, T, m)

- Features: `cf_alg_order`, moneyness, T. `s_analytic` is removed.
- For each filter f in the catalogue C: a random forest regressor (scikit-learn defaults, 200 trees, `random_state` = seed) on log of the first successful N of filter f, trained on the training rows where f reaches the tolerance on the labelling grid. A filter with fewer than 100 such rows is left out of that fit.
- Prediction with the first T trees of the forest (T in {25, 50, 100, 200}). The first T trees of a 200-tree forest with a given `random_state` are exactly the trees of a T-tree forest with that `random_state` (checked in scikit-learn 1.8.0).
- Per filter, the 0.90 quantile across the T per-tree predictions of log N, exponentiated, gives N̂_f. This is the rule of the thesis; the 0.90 quantile is a heuristic and not a 90% confidence bound.
- Filter: f* = argmin over f of N̂_f.
- Margin: N_out = G⁺(m · N̂_{f*}), where G is the 16-point grid {24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096} and G⁺(x) is the smallest grid value ≥ x, or 4096 if x > 4096.
- Price: COS with filter f*, N_out terms, L = 10.

## 4. Labels, success and stability

- Tolerance ε = 10⁻⁶ on the absolute price error against the dual-oracle reference.
- Training target of filter f: its first successful N on the 13-point labelling grid (24 to 1536). For the nine original filters this is the `<f>_N` column of the dataset.
- Price grid: the COS price of every row for every filter and every N in G, computed once (`price_grid.py` method: the characteristic function and payoff coefficients are evaluated once up to N = 4096 and each (filter, N) price is a weighted partial sum). Twelve filters: the nine of the catalogue plus exponential p = 8, 12, 16 (same Gottlieb-Shu form, α = −log ε_machine). Every price the rules use is read from this grid, because every rule returns N on G.
- Success: |price − reference| < ε.
- Stable success: success at N_out and at every larger N of G up to 4096. This checks stability only on the finite grid.

## 5. Margin calibration

- Margin list M = {1, 1.25, 1.5, 2, 3, 4, 6, 8, 16}. Target τ = 99.5%.
- m* = the smallest m in M whose success rate on the calibration subset is at least τ. If no m reaches τ, m* = 16 and the case is flagged.
- The held-out family is never used to choose m.
- For an outer held-out family H with training families A and B, two calibration schemes:
  - **CAL-F (primary, family shift)**: fit the rule on A alone and score it on all rows of B; fit on B alone and score it on A. The calibration success rate at m is the pooled rate over both. The deployed rule is then fitted on all rows of A and B and used with m*.
  - **CAL-R (secondary, random split)**: a random 20% of the rows of A and B (generator `numpy.random.default_rng(seed)`) is the calibration subset. The rule is fitted on the other 80%, m* is chosen on the 20%, and the deployed rule is that 80% fit.
- Reaching τ on the calibration subset does not guarantee τ on an unseen family. This is empirical calibration.

## 6. Configurations

- Catalogues: **C2 = {none, exp_p6} (main)**; C9 = the nine original filters (comparison); CH = {none, exp_p6, exp_p8, exp_p12, exp_p16} (secondary).
- Tree counts T in {25, 50, 100, 200}.
- Seeds: 20260513 (headline), 7, 101, 2027, 31337, 99. Outer folds: VG, CGMY, NIG (leave one family out).
- Every (catalogue, T, scheme) gets its own m* per (seed, outer fold).

## 7. Baselines (no learning)

- **Fixed N, calibrated**: for f in {none, exp_p6}, N_fix = the smallest N in G whose success rate on all rows of the two training families is at least 99.5%. The full fixed-N curve is also reported.
- **Adaptive doubling**: N_k = 32 · 2^k for k = 0, ..., 7 (32 to 4096), fixed filter f in {none, exp_p6}. Stop at the first k ≥ 1 with |P(N_k) − P(N_{k−1})| < δ and return P(N_k); if no k stops, return P(4096). δ = 10⁻⁶ (= ε) and δ = 10⁻⁷. The reference price is used only to score the returned price, never to stop.

## 8. Choice of the final configuration (training families only)

- The final configuration is R(C2, T*, m*) with scheme CAL-F.
- T* is the tree count with the lowest estimated batch-mode cost per option on the CAL-F calibration subsets, averaged over the 18 (seed, outer fold) cases. The estimate is t_feature + t_prediction(C2, T) + the mean COS time at the (f*, N_out) chosen on the calibration rows, with the batch timings of Section 10. If two tree counts are within 2% of each other, the smaller one is taken.
- For the final assessment the deployed rule uses the headline seed 20260513; the other five seeds are reported next to it.
- The other configurations (C2 with every T, C9 and CH at T*, CAL-R) are also run on F and reported as secondary, against the same frozen choice.

## 9. Final assessment on F

- For each held-out family H: the rule is fitted and calibrated on the v5 rows of the other two families exactly as in Sections 5 and 8, and scored on the F rows of H. Baselines: fixed N calibrated on the v5 rows of the other two families; adaptive doubling.
- Reported per held-out family and pooled over the three.
- Comparable reliability (fixed here): the learned rule is said to reduce total cost at comparable reliability against a baseline, in a given mode, if its success rate is at least the baseline's minus 0.5 percentage points and its total time per option is lower. This is a descriptive statement and not a hypothesis test.

## 10. Metrics and cost

- Accuracy: success rate, stable-success rate, mean and median N, absolute error p99, p99.9 and maximum. Over failures: count, error/ε (median, 90th percentile, maximum), shares with error > 10ε and > 100ε, and the number of grid steps between N_out and the first successful N of f*. Coverage of the 0.90 quantile (share with N̂_{f*} ≥ first successful N of f*).
- Cost, measured single-threaded on this machine (BLAS/OpenMP threads = 1, forest `n_jobs` = 1), median over repeats:
  - **Single option**: each option alone, end to end. Learned: `cf_alg_order` + forest prediction for one row (one scikit-learn call per tree and filter) + one COS price. Fixed: one COS price. Adaptive: (a) independent COS calls at each N_k up to the stop; (b) term reuse: the characteristic function and payoff coefficients are computed once per new frequency and every level reuses the previous terms. A "free prediction" lower bound (feature + COS only) is also reported for the learned rule.
  - **Batch**: 10,000 options at once, everything vectorised with NumPy: features, one forest call per tree for the whole batch, COS grouped by (family, filter, N). Adaptive in batch: vectorised doubling over the options not yet stopped, with and without term reuse. The batch pricer is checked against `cos_put_price` before timing.
  - **One-off costs, reported separately**: label generation per training row (reference price, dual-oracle check, price grid), forest fitting per configuration, calibration. Break-even volume: one-off cost divided by the per-option saving against the cheapest comparable baseline, when the saving is positive.

## 11. Exploratory outputs on v5

All v5 results (calibration sweep, tree counts, catalogues, high-order filters, costs) are labelled exploratory in every table and text. The v5 held-out-family results are not used for any choice in Section 8.

## 12. Text items

- Origin of `s_analytic`: the smoothness table of the initial research plan (`deep_research_draft.md`, Table 1), a heuristic convention without a derivation.
- `cf_alg_order` against 2T/ν on VG: the finite-band slope and its gap to the asymptotic exponent, recomputed by script.
