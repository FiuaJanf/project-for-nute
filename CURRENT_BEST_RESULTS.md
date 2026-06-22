# Current Best Nitrogen Level Results

Most historical results use the fixed 5-fold group split for `Leaf nitrogen concentration`.
The old formal report baseline is `0.5619047619` accuracy.

## NUtE Research Branch

The recommended scientific reporting line is now:

> Can standardized maize leaf RGB images predict nitrogen utilization efficiency (`NUtE`)?

Important data correction:

`表型数据（6.11）(1).xlsx` corrected `TotalN` and `NUtE`. The previous NUtE headline result
(`R² 0.460`) used the old labels and is now superseded. See `PHENOTYPE_611_AUDIT.md`.

Current 6.11-corrected model-selection and stress-test results:

| Target | Setting | MAE | RMSE | R2 | Role |
| --- | --- | ---: | ---: | ---: | --- |
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | `0.168` | `0.221` | `0.207` | field diagnosis / application line |
| TotalN | V10/PL1 single-image, 6.11 corrected, global validation-selected `hybrid_vote` | `0.634` | `0.798` | `0.244` | corrected comparison line |
| NUtE | V10/PL1 single-image, 6.11 corrected, global validation-selected `extra_trees` | `4.890` | `6.565` | `0.188` | **current corrected single-image research result** |
| NUtE | V10/PL1 single-image, 6.11 corrected unseen-variety stress test | `4.949` | `6.371` | `0.170` | 10 repeated variety-held-out splits; Pearson `0.419` |
| NUtE | group multi-image, no U-Net, 6.11 corrected | `4.855` | `6.485` | `0.197` | corrected group comparison |
| NUtE | group multi-image, with U-Net, 6.11 corrected | `4.771` | `6.422` | `0.212` | corrected U-Net group comparison |

Interpretation:

- After correcting `TotalN`/`NUtE`, the NUtE signal is weaker than previously reported but still positive.
- The current fair single-image NUtE number is **R² 0.188, RMSE 6.565** with V10/PL1 enhanced features and validation-selected `extra_trees`.
- A stricter unseen-variety check gives R² `0.170`, RMSE `6.371`, Pearson `0.419`, Spearman `0.427`, QWK `0.321`, and zero variety/group leakage. This supports weak-to-moderate transferable signal, not strong exact prediction.
- U-Net features still have a modest positive effect on the corrected NUtE group-level route (R² `0.197` → `0.212`), but the current single-image demo model does not use U-Net.
- Use `best_by_validation` as the fair report number. `best_observed_test` is exploratory only.

Additional booster check:

- Tested LightGBM, XGBoost, CatBoost, HistGradientBoosting, ExtraTrees grids, and train-fold SelectKBest + ExtraTrees in `scripts/nute_booster_experiments.py`.
- On the corrected labels, the original `run_split_folds.py` candidate pool selected `extra_trees` and beat the previously tuned 1000-tree model by validation-selection protocol.
- Corrected low/medium/high screening is weaker than before: best checked QWK is about `0.40` in the booster run and `0.321` in the unseen-variety stress test.

Corrected high-vs-low binary classification check:

- See `BINARY_EFFICIENCY_CLASSIFICATION_611.md`.
- See `BINARY_SPLIT_STRATEGY_COMPARISON_611.md` for the direct median-split vs drop-middle comparison.
- See `NUTE_BINARY_OVERFIT_CONTROL_611.md` for the regularized overfit-control rerun.
- After overfit control, `NUtE` all-sample median high/low classification reaches accuracy `0.687` on the fixed group split with `select80_svm_linear_c0p1`.
- If the task is changed to only classify the low/high extremes, the regularized `NUtE` model reaches accuracy `0.742` for low/high thirds and `0.744` for low/high quartiles. The train-validation AUC gap drops from about `0.14-0.17` to about `0.05-0.07`.
- A random-split diagnostic can occasionally reach `0.817` on low/high quartiles, but the 50-split mean is `0.730`. Therefore `0.8` is possible under a favorable/easier split, but not yet a stable strict result in this project.

See `NUTE_RESEARCH_DIRECTION.md` for the teacher-facing framing and reproduce commands.

## Recommended Reporting Tiers

1. Strict original validation-selected U-feature model:
   - Accuracy: `0.5888888889`
   - Macro-F1: `0.5862349717`
   - Gain vs old baseline: `+2.70` percentage points
   - Output: `outputs/nitrogen_level_classifier/group_ensemble_refit_unet_t052_unetonly_cwide_accselect_rankacc`

2. Validation-auto selection within domain-constrained low-to-medium fixed fusion rules:
   - Model: `fusion_low_to_medium_soft_mean_m1p0`
   - Accuracy: `0.6126984127`
   - Macro-F1: `0.6091613473`
   - Gain vs old baseline: `+5.08` percentage points
   - Output: `outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect`
   - Note: The candidate family is predeclared as ordinal low-to-medium soft correction rules.

3. Validation-auto selection within all predefined fixed fusion rules:
   - Model: `fusion_majority_else_soft_bothweighted_m1p0`
   - Accuracy: `0.6095238095`
   - Macro-F1: `0.6063018896`
   - Gain vs old baseline: `+4.76` percentage points
   - Output: `outputs/nitrogen_level_classifier/group_strategy_fusion_softscore_grid_fixedselect_kmid2_kcombo_regmeta_accselect`
   - Note: This excludes validation-fit meta learners because they overfit validation.

4. Current best predefined final algorithm:
   - Model: `fusion_low_to_medium_soft_mean_m0p85`
   - Accuracy: `0.6142857143`
   - Macro-F1: `0.6106479674`
   - Gain vs old baseline: `+5.24` percentage points
   - Output: `outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect`
   - Rule: Use the three-strategy majority vote, but allow a conservative soft-score override only from low to medium when the mean soft margin is at least `0.85`.

## Ordinal Diagnostics

Run:

```powershell
python -B analyze_ordinal_nitrogen_diagnostics.py
```

Outputs:

- `outputs/nitrogen_level_classifier/ordinal_diagnostics/ordinal_diagnostics_summary.csv`
- `outputs/nitrogen_level_classifier/ordinal_diagnostics/ORDINAL_DIAGNOSTICS.md`

Key interpretation:

- The five folds reuse the same 126 held-out groups, so the 630 pooled test rows are correlated. Accuracy confidence intervals should use effective `N=126`; around 60% accuracy, the 95% half-width is about `+/-8.5` percentage points.
- For the current best fixed fusion, pooled accuracy is `61.43%`, within-1 accuracy is `91.75%`, and quadratic weighted kappa is `0.478`.
- Most errors are adjacent class errors: current best fixed fusion has `78.60%` adjacent errors among mistakes.
- Wrong predictions are much closer to the train tertile boundaries than correct predictions: median distance `0.0550` vs `0.1097`.
- This supports reporting the task as an ordinal/thresholded continuous target. It does not prove that small differences such as `61.27%` vs `61.43%` are statistically meaningful.
- Continuous regression to nitrogen followed by train-threshold cutting was tested after the original package. It did not beat the classification/fusion route: validation-selected regression-to-cut reached `52.54%`, and exploratory best observed reached `55.08%`.
- Validation-calibrated regression score thresholds were also tested after the second external critique. Validation-selected calibrated regression reached only `52.86%` accuracy / `51.07%` Macro-F1 on test; exploratory best observed reached `55.40%` / `53.93%`. Its QWK (`0.360` selected, `0.383` exploratory) remained below the current fixed fusion QWK (`0.478`), so the high within-1 result from uncalibrated regression should not be interpreted as superior ordinal ranking by itself.
- A follow-up strict validation-selected retry using macro-F1 for low-to-medium fixed fusion selection reached `61.27%` accuracy / `60.92%` Macro-F1, matching but not exceeding the existing validation-auto low-to-medium result.

## Reproduce

Run:

```powershell
.\reproduce_best_results.ps1
```

The script checks cached features and reruns the formal U-feature result plus the two current fusion results.

## Regression Branch Update

The current single-image demo model remains:

- Model: `R3 / PL1 / calibrated fold ensemble`
- MAE: `0.168`
- RMSE: `0.221`
- R2: `0.207`
- Output: `outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib`

A new group-level continuous regression optimization was added to match the
latest group-level feature path. It uses all-view/all-plant group features,
cross-view aggregate/delta features, enhanced R3/PL1 features, validation-only
model selection, and train+validation refit before test prediction.

Strict validation-selected result without U-Net features:

- Model: `val_top3_invval_weight`
- Members: `extra_trees_f160;ridgecv_f600;bayesian_f600`
- Features: `2715`
- MAE: `0.165`
- RMSE: `0.217`
- R2: `0.238`
- Output: `outputs/regression/group_refit_enriched_no_unet`

Same path with `t052` U-Net features:

- Model: `val_top3_invval_weight`
- Features: `3416`
- MAE: `0.165`
- RMSE: `0.217`
- R2: `0.234`
- Output: `outputs/regression/group_refit_enriched_unet_t052`

Interpretation: group-level regression improved over the single-image demo and
the older group aggregate baseline, but U-Net features did not improve the
continuous regression result in this run. The U-Net contribution is still better
reported through the nitrogen-level classification branch.

## NUtE Level Classification (Regression-to-Tertile)

Based on V10/PL1 enhanced `extra_trees` 5-fold predictions, using fold-local
train-set NUtE tertile cut-points to map continuous predictions to low/medium/high
levels. No data leakage.

| Metric | Value |
| --- | ---: |
| Accuracy (pooled) | 57.90% |
| Balanced Accuracy | 58.06% |
| Macro-F1 | 0.5663 |
| Within-1 Accuracy | 93.71% |
| Quadratic Weighted Kappa | 0.5721 |
| Adjacent errors / all errors | 85.06% |

Per-class recall: Low 0.5625, Medium 0.3518, High 0.8274.

Key takeaway: The middle class is ambiguous (recall 0.352), but within-1 accuracy
is 93.7% and QWK 0.572 is higher than leaf-nitrogen regression-to-cut (QWK 0.36-0.38).
The practical value is low-vs-high screening: the model distinguishes NUtE extremes
fairly well from standardized leaf RGB images.

Output: `outputs/target_probe/nute_level_classification/NUTE_LEVEL_CLASSIFICATION.md`
Reproduce: `python -B analyze_nute_level_from_predictions.py`

## NUtE Feature Explainability

Current lightweight interpretation uses V10/PL1 enhanced-feature fold importances.

| Feature Group | Feature Count | Mean Rank | Takeaway |
| --- | ---: | ---: | --- |
| color | 434 | 310.3 | strongest group |
| shape | 10 | 361.2 | secondary, limited by small feature count |
| texture | 221 | 418.4 | weaker than color overall |
| spatial | 36 | 424.9 | weaker than color overall |

Top-20 consistency check: 16 features appear in the top-20 of at least 3 folds,
and all 16 are color-derived. The most stable feature is
`f_index_g_ratio_skew` (top-20 in all 5 folds, mean rank 4.4).

Use this as model interpretation only: it suggests the current NUtE model mostly
uses leaf color / vegetation-index signals, not that color alone causally
determines NUtE.

Output: `outputs/target_probe/nute_level_classification/FEATURE_EXPLAINABILITY.md`
Reproduce: `python -B analyze_nute_feature_importance.py`
