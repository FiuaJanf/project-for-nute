# NUtE Accuracy Overhaul Summary (6.11 corrected)

## Direct Answer

No new route is stable enough to replace the formal 6.11 baseline in the PPT or demo.
The best fixed-split `median_all` accuracy rose only slightly above baseline, and the repeated/unseen checks do not confirm a robust replacement.

## Current Baseline

- Formal route: 6.11-corrected NUtE, V10/PL1 single image, enhanced `hand_701`, fixed group split.
- Continuous demo bundle: `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`.
- Full-sample high/low baseline: accuracy `0.687`, balanced accuracy `0.691`, AUC about `0.727`.
- Extreme high/low baseline: accuracy `0.742-0.744`.
- Repeated 30-split baseline-like check: accuracy `0.676 +/- 0.029`, AUC `0.689 +/- 0.035`, leakage `0`.
- Unseen-variety continuous stress test: R2 `0.170`, Pearson `0.419`, Spearman `0.427`, leakage `0`.
- Unseen-variety binary high/low: accuracy `0.674 +/- 0.024`, AUC `0.697 +/- 0.031`.

## Routes Tried

- Input route scan: R1/R3/V5/V10 with PL1/PL2 using regular feature caches and predeclared classifiers.
- V10/PL1 `hand_701` model search: linear/RBF SVM, logistic, ridge, ExtraTrees, RandomForest, HistGradientBoosting, LightGBM, XGBoost, CatBoost, PCA/logistic.
- Sample-bag / plot-level multi-image aggregation: all-view/all-plant aggregate features and image-score pooling with mean, median, vote fraction, max-confidence, and confidence-weighted pooling.
- Feature route scan: stable top-50/top-100/top-200/top-300 features.
- Fusion routes: soft voting, probability averaging, and regression/classification fusion.
- Selective prediction: fixed-split and unseen-variety high-confidence modes with coverage reported.
- Validation routes: fixed group split, repeated group split, unseen-variety split, leakage checks, train-val AUC gaps, and NUtE distribution checks inherited from the component scripts.

## Best Fixed-Split Results

- Best `median_all`: `0.694` accuracy from `input_scan_regular_v10_pl2_median_all` (single_image V10/PL2, model `select80_svm_linear_c0p1`). This exceeds `0.687` by about `0.007`, but lacks stable repeated/unseen confirmation.
- Best `extreme_33`: `0.749` accuracy from `input_scan_regular_v5_pl2_extreme_33`. It is only marginally above the `0.742-0.744` extreme baseline.
- Best `extreme_25`: `0.748` accuracy from `input_scan_regular_r1_pl1_extreme_25`. It is also only marginally above the existing extreme baseline.
- Best selective mode: `0.759` accuracy from `baseline_selective::coverage_40`; coverage and retained count must be reported, so it is not a full-sample replacement.

## Failed Or Non-Replacement Routes

- Long model search did not beat baseline: the validation-selected random forest reached fixed-split accuracy `0.655` and had train-val AUC gap about `0.309`.
- Group feature aggregation reached fixed-split accuracy `0.690`, but with a large train-val AUC gap about `0.297`; this is not enough to replace baseline.
- Ensemble/regression fusion topped out around accuracy `0.666` on the fixed split.
- Stable selected features did not improve the formal line; the baseline-like SVM on stable features stayed around `0.687`.
- Input route scans found small fixed-split gains such as V10/PL2 `0.694` and V5/PL2 extreme_33 `0.749`, but these were not backed by repeated/unseen validation and should be treated as leads, not headline results.

## Decision

- Exceeds baseline accuracy `0.687`? Fixed-split only, yes by a very small margin; stable validation, no.
- Exceeds extreme baseline `0.742-0.744`? Marginally in fixed-split input scans; not proven stable.
- Train-val gap or overfitting? Yes for tree/boosting/group-feature candidates; gaps around `0.22-0.32` are too large for replacement.
- Repeated split stable? Baseline-like signal stays positive but modest; new candidates do not improve it.
- Unseen-variety still valid? Yes, but modest: binary accuracy about `0.674`, continuous R2 about `0.170`.
- Replace PPT main result? No.
- Replace demo model? No.
- New replacement model path: none. Keep `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib` as the default demo/reference model.

## Files

- Leaderboard rows: `154` in `leaderboard_all_candidates.csv`.
- Model card: `BEST_MODEL_CARD.md`.
- Baseline archive: `outputs/archive_baseline_611_before_accuracy_overhaul/`.
