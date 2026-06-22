# Useful Commands

## Check Dataset

```powershell
python -B check_dataset.py
```

The project now auto-detects the most complete phenotype workbook and should use:

```text
表型数据最终版.xlsx
target = Leaf nitrogen concentration
```

## Run Best Single Baseline

```powershell
python -B run_baseline.py --view R3 --plant 1 --feature-set color_texture --fast --output-dir outputs/baselines/leaf_nitrogen_concentration/r3_pl1_color_texture
```

## Run View And Plant Experiments

```powershell
python -B run_experiments.py --views R1 R3 V5 V10 --plants 1 2 --fast --output-root outputs/experiments
```

## Run Feature Ablation

```powershell
python -B run_experiments.py --views R3 --plants 1 --feature-sets color vegetation shape texture color_vegetation color_shape color_texture all --fast --output-root outputs/experiments_ablation
```

## Make 75/15/10 Five-Fold Splits

```powershell
python -B make_splits.py --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed --output-dir outputs/splits/leaf_nitrogen_concentration_75_15_10
```

## Run Five-Fold Validation

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --fast --features-csv outputs/experiments/leaf_nitrogen_concentration/_feature_cache/features__view_r3__plant_1__limit_all__seed_42.csv --output-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration
```

## Run Hybrid Single-Image Validation

This uses the expanded image features and the current stable model pool,
including `tree_vote`, feature-selected BayesianRidge, and `hybrid_vote`.

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote
```

Current hybrid result:

```text
R3 / PL1 / enhanced all features + hybrid_vote: MAE 0.170, RMSE 0.224, R2 0.190
```

Current calibrated fold-ensemble result:

```text
R3 / PL1 / calibrated five-fold ensemble: MAE 0.168, RMSE 0.221, R2 0.207
```

## Optional Optimization Experiments

These are experimental switches. They keep the fixed 10% test set and fit
feature selection inside each fold on train only. Current results did not beat
the main model, so they are not the default demo model.

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --feature-selection mi --mi-threshold 0.01 --mi-min-features 56 --output-root outputs/optimization/mi_feature_selection
```

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --feature-selection rf_importance --rf-selection-threshold median --output-root outputs/optimization/rf_feature_selection
```

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --include-stacking --output-root outputs/optimization/stacking_candidate
```

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --include-calibration --output-root outputs/optimization/calibration_candidate
python -B analyze_predictions.py --fold-root outputs/optimization/calibration_candidate/view_r3__plant_1__feature_all --output-dir outputs/optimization/calibration_candidate_analysis
python -B make_fold_ensemble_model.py --fold-root outputs/optimization/calibration_candidate/view_r3__plant_1__feature_all --output-dir outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble
```

## Train Legacy Single Demo Model

This is the older single-bundle demo model trained on all selected R3 / PL1
samples. The current default demo model is the calibrated fold ensemble above.

```powershell
python -B train_final_model.py --view R3 --plant 1 --feature-set all --model-name hybrid_vote --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-dir outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote
```

## Analyze Residuals And Ensemble

```powershell
python -B analyze_predictions.py --fold-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration/view_r3__plant_1__feature_all --output-dir outputs/analysis/leaf_nitrogen_r3_pl1_all_ensemble
```

Enhanced residual and ensemble analysis:

```powershell
python -B analyze_predictions.py --fold-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/view_r3__plant_1__feature_all --output-dir outputs/analysis/leaf_nitrogen_r3_pl1_hybrid_vote_ensemble
```

Current enhanced ensemble result:

```text
MAE 0.169, RMSE 0.222, R2 0.201
```

## Run Multi-Image Aggregate Five-Fold

```powershell
python -B run_group_aggregate_folds.py --feature-set all --fast --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --feature-cache-dir outputs/experiments/leaf_nitrogen_concentration/_feature_cache --output-root outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants
```

## Run Updated Group-Level Regression

This uses the latest group-level feature path from the classification branch:
all-view/all-plant aggregate features, cross-view dynamics, enhanced R3/PL1
features, validation-selected model choice, and train+validation refit.

Current strict no-U-Net result:

```text
MAE 0.165, RMSE 0.217, R2 0.238
```

Run:

```powershell
python -B optimize_group_regression_refit_nitrogen.py --k-values 80,160,320,600 --tree-estimators 80 --unet-features none --output-dir outputs/regression/group_refit_enriched_no_unet
```

U-Net comparison run:

```powershell
python -B optimize_group_regression_refit_nitrogen.py --k-values 80,160,320,600 --tree-estimators 80 --output-dir outputs/regression/group_refit_enriched_unet_t052
```

The U-Net comparison was slightly lower on strict continuous regression in this
run, so keep the single-image demo model unchanged and report U-Net primarily
through the level-classification branch.

## Run NUtE Research Target Experiments

The recommended scientific question is now whether standardized maize leaf RGB
images can predict nitrogen utilization efficiency (`NUtE`). Keep leaf nitrogen
concentration as the application demo target and use `TotalN` as a comparison.

Important correction: `TotalN` and `NUtE` should now use `表型数据（6.11）(1).xlsx`.
The old NUtE R2 `0.460` result is superseded. Use the corrected commands below.

Create corrected split files:

```powershell
python -B make_splits.py --target NUtE --output-dir outputs\splits\nute_6_11_75_15_10 --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed
```

Corrected single-image NUtE:

```powershell
python -B run_split_folds.py --target NUtE --splits-dir outputs\splits\nute_6_11_75_15_10 --view V10 --plant 1 --feature-set all --features-csv outputs\target_probe\nute_v10_pl1_enhanced_global_selection\_feature_cache\features__view_v10__plant_1__seed_42.csv --fast --output-root outputs\target_probe\nute_611_v10_pl1_5fold_fast
```

Current corrected result:

```text
NUtE V10/PL1 corrected global-selected extra_trees: MAE 4.890, RMSE 6.565, R2 0.188
```

Corrected TotalN comparison:

```powershell
python -B run_split_folds.py --target TotalN --splits-dir outputs\splits\nute_6_11_75_15_10 --view V10 --plant 1 --feature-set all --features-csv outputs\target_probe\nute_v10_pl1_enhanced_global_selection\_feature_cache\features__view_v10__plant_1__seed_42.csv --fast --output-root outputs\target_probe\totaln_611_v10_pl1_5fold_fast
```

Current corrected TotalN result:

```text
TotalN V10/PL1 corrected global-selected hybrid_vote: MAE 0.634, RMSE 0.798, R2 0.244
```

Corrected NUtE high/low binary classification with overfit control:

```powershell
python -B scripts\evaluate_binary_efficiency_classification.py --targets NUtE --cohorts all --modes median_all,extreme_33,extreme_25 --output-dir outputs\target_probe\binary_nute_611_v10_pl1_overfit_control --models select50_svm_rbf_c0p1,select50_svm_rbf_c0p3,select80_svm_rbf_c0p1,select80_svm_rbf_c0p3,select80_svm_rbf_c0p6,select120_svm_rbf_c0p1,select120_svm_rbf_c0p3,select120_svm_rbf_c0p6,select160_svm_rbf_c0p3,select160_svm_rbf_c0p6,select200_svm_rbf,select80_svm_linear_c0p1,select120_svm_linear_c0p1,select80_logistic_l2_c0p1,select120_logistic_l2,select160_logistic_l2_c0p2,extra_trees_500,extra_trees_500_leaf3,extra_trees_500_leaf5,random_forest_500_leaf3,random_forest_500_leaf5,hist_gbdt_regularized
```

Current corrected overfit-controlled binary result:

```text
median_all:  select80_svm_linear_c0p1, accuracy 0.687, train-val AUC gap 0.066
extreme_33:  select80_svm_rbf_c0p1,    accuracy 0.742, train-val AUC gap 0.047
extreme_25:  select80_svm_rbf_c0p1,    accuracy 0.744, train-val AUC gap 0.053
```

Corrected NUtE unseen-variety check:

```powershell
python -B scripts\nute_unseen_variety_check.py --include-baselines --n-repeats 10
```

Current corrected unseen-variety result:

```text
NUtE unseen-variety corrected: MAE 4.949, RMSE 6.371, R2 0.170, Pearson 0.419, Spearman 0.427, QWK 0.321
```

Corrected group-level NUtE:

```powershell
python -B optimize_group_regression_refit_nitrogen.py --target NUtE --k-values 80,160,320,600 --tree-estimators 80 --unet-features none --output-dir outputs\target_probe\group_nute_611_refit_enriched_no_unet
python -B optimize_group_regression_refit_nitrogen.py --target NUtE --k-values 80,160,320,600 --tree-estimators 80 --output-dir outputs\target_probe\group_nute_611_refit_enriched_unet_t052
```

Current corrected group-level result:

```text
No U-Net:   MAE 4.855, RMSE 6.485, R2 0.197
With U-Net: MAE 4.771, RMSE 6.422, R2 0.212
```

Train corrected NUtE demo bundle:

```powershell
python -B train_final_model.py --target NUtE --view V10 --plant 1 --feature-set all --model-name extra_trees --features-csv outputs\target_probe\nute_v10_pl1_enhanced_global_selection\_feature_cache\features__view_v10__plant_1__seed_42.csv --fast --output-dir outputs\final_models\nute_611_v10_pl1_extra_trees
```

Pre-6.11 historical single-image target comparison:

Historical V10/PL1 NUtE single-image run (old labels; do not use as current result):

```powershell
# First extract enhanced V10/PL1 features (only needed once):
python -B extract_v10_features.py --view V10 --plant 1 --output-dir outputs/target_probe/nute_v10_pl1_enhanced_global_selection

# Then run the original V10/PL1 baseline 5-fold:
python -B run_split_folds.py --target NUtE --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view V10 --plant 1 --feature-set all --fast --features-csv outputs/target_probe/nute_v10_pl1_enhanced_global_selection/_feature_cache/features__view_v10__plant_1__seed_42.csv --output-root outputs/target_probe/nute_v10_pl1_enhanced_global_selection

# Tuned booster / ExtraTrees comparison:
python -B scripts\nute_booster_experiments.py --output-dir outputs\target_probe\nute_booster_experiments_v10_pl1_selectk --models extra_trees_1000_mf040_leaf1,select100_extra_trees_700_mf040_leaf1,select200_extra_trees_700_mf040_leaf1,select350_extra_trees_700_mf040_leaf1

# Train the historical/superseded old-label NUtE demo bundle:
python -B scripts\nute_booster_experiments.py --only-save-final-model --save-final-model-dir outputs\final_models\nute_v10_pl1_extra_trees_1000_mf040_leaf1 --final-model-name extra_trees_1000_mf040_leaf1 --models extra_trees_1000_mf040_leaf1
```

Previous R3/PL1 commands (keep for comparison):

```powershell
python -B run_split_folds.py --target NUtE --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/target_probe/nute_r3_pl1_5fold_fast
python -B run_split_folds.py --target NUtE --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/target_probe/nute_r3_pl1_enhanced_global_selection
python -B run_split_folds.py --target TotalN --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/target_probe/totaln_r3_pl1_5fold_fast
```

Historical pre-6.11 single-image comparison, do not report as current:

```text
NUtE V10/PL1 tuned extra_trees_1000_mf040_leaf1: MAE 7.670, RMSE 10.251, R2 0.460  ← superseded by 6.11 correction
NUtE V10/PL1 enhanced global-selected extra_trees: MAE 7.624, RMSE 10.325, R2 0.452  ← previous V10 baseline
NUtE V10/PL1 enhanced tree_vote:                MAE 7.723, RMSE 10.396, R2 0.445
NUtE R3/PL1 enhanced global-selected tree_vote: MAE 7.710, RMSE 10.379, R2 0.440  ← superseded historical result
NUtE R3/PL1 per-fold validation-selected:       MAE 7.822, RMSE 10.524, R2 0.424
TotalN:                                         MAE 0.475, RMSE 0.617, R2 0.222
Leaf nitrogen concentration calibrated demo:    MAE 0.168, RMSE 0.221, R2 0.207
```

Historical pre-6.11 unseen-variety NUtE stress test:

```powershell
python -B scripts\nute_unseen_variety_check.py --include-baselines --n-repeats 10
```

Historical pre-6.11 result, superseded by the corrected unseen-variety result above:

```text
Main model: extra_trees_1000_mf040_leaf1
Split rule: 10 repeated variety-held-out splits, about 20% varieties held out each repeat
Leakage check: max variety/group overlap = 0
MAE 7.784, RMSE 10.537, R2 0.379
Pearson 0.619, Spearman 0.615
Level accuracy 59.4%, within-1 94.3%, QWK 0.590
```

Outputs:

```text
outputs/target_probe/nute_unseen_variety_check/metrics_summary.json
outputs/target_probe/nute_unseen_variety_check/predictions.csv
outputs/target_probe/nute_unseen_variety_check/split_summary.csv
outputs/target_probe/nute_unseen_variety_check/NUTE_UNSEEN_VARIETY_CHECK.md
```

Booster/feature-selection check:

```text
Pre-6.11 ExtraTrees grid: best continuous model = extra_trees_1000_mf040_leaf1, R2 0.460, RMSE 10.251. Superseded after label correction.
LightGBM/XGBoost/CatBoost did not beat tuned ExtraTrees for continuous NUtE regression.
select100_extra_trees_700_mf040_leaf1 improved level-screening QWK to 0.605, but continuous R2 stayed near 0.451.
```

Optional NUtE calibration check:

```powershell
python -B run_split_folds.py --target NUtE --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --include-calibration --output-root outputs/target_probe/nute_r3_pl1_enhanced_global_calibration
```

Calibration was not better in this run:

```text
Global calibrated selection: tree_vote_calibrated, RMSE 10.434, R2 0.434
Keep this only as a historical calibration check; the corrected NUtE single-image main result is
V10/PL1 enhanced `extra_trees` (RMSE 6.565, R2 0.188).
```

NUtE view/plant scan using ordinary 106-feature caches:

```powershell
$views = @('R1','R3','V5','V10')
$plants = @('1','2')
foreach ($view in $views) {
  foreach ($plant in $plants) {
    $slugView = $view.ToLower()
    $featureCsv = "outputs\experiments\leaf_nitrogen_concentration\_feature_cache\features__view_$slugView`__plant_$plant`__limit_all__seed_42.csv"
    python -B run_split_folds.py --target NUtE --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view $view --plant $plant --feature-set all --features-csv $featureCsv --fast --output-root outputs/target_probe/nute_view_scan_regular_features
  }
}
```

Current scan top rows:

```text
V10/PL1 ordinary features: R2 0.411, RMSE 10.708
R3/PL1 ordinary features:  R2 0.411, RMSE 10.645
R3/PL1 enhanced features + global tree_vote: R2 0.440, RMSE 10.379
V10/PL1 enhanced features + global extra_trees: R2 0.452, RMSE 10.325
V10/PL1 enhanced features + tuned ExtraTrees: R2 0.460, RMSE 10.251  ← superseded by 6.11 correction
```

Group-level NUtE comparison:

```powershell
python -B optimize_group_regression_refit_nitrogen.py --target NUtE --k-values 80,160,320,600 --tree-estimators 80 --unet-features none --output-dir outputs/target_probe/group_nute_refit_enriched_no_unet
python -B optimize_group_regression_refit_nitrogen.py --target NUtE --k-values 80,160,320,600 --tree-estimators 80 --output-dir outputs/target_probe/group_nute_refit_enriched_unet_t052
```

Historical pre-6.11 validation-selected NUtE group result:

```text
No U-Net:   MAE 7.768, RMSE 10.613, R2 0.414
With U-Net: MAE 7.712, RMSE 10.516, R2 0.425
```

Use `best_by_validation` for formal reporting. `best_observed_test` is only an
exploratory signal for future optimization.

## NUtE Level Classification (Regression-to-Tertile, Historical Pre-6.11)

This older branch converted V10/PL1 `extra_trees` 5-fold continuous NUtE predictions
to low/medium/high potential levels using fold-local train-set tertile thresholds.
It was useful for exploration, but it is **historical pre-6.11** and should not be
reported as the current corrected result.

```powershell
python -B analyze_nute_level_from_predictions.py
```

Outputs:

```text
outputs/target_probe/nute_level_classification/NUTE_LEVEL_CLASSIFICATION.md
outputs/target_probe/nute_level_classification/pooled_metrics.json
outputs/target_probe/nute_level_classification/predictions_with_levels.csv
outputs/target_probe/nute_level_classification/fold_thresholds.json
outputs/target_probe/nute_level_classification/fold_level_summary.csv
```

Historical pre-6.11 result: pooled accuracy 57.90%, within-1 93.71%, QWK 0.572.
Medium-class recall was low (0.352), which is why the corrected formal reporting
now recommends high/low binary screening instead.

Current corrected high/low binary result to report:

```text
median_all: accuracy 0.687, balanced accuracy 0.691, train-val AUC gap 0.066
extreme high/low: accuracy 0.742-0.744
```

## Pretrained Embedding Probe For Corrected 6.11 NUtE

Small probe only. This does not replace the current reporting line.

```powershell
python scripts\pretrained_embedding_probe_611.py
```

Outputs:

```text
outputs/target_probe/pretrained_embedding_probe_611/
PRETRAINED_EMBEDDING_PROBE_611.md
```

Current conclusion: ResNet18 crop embedding did not clearly improve corrected
NUtE. `hand_701` regression R2 was `0.195` in the probe, while
`hand_701_plus_deep_embedding` dropped to `0.175`; binary AUC also dropped from
`0.728` to `0.720`.

## Run Unseen-Variety Split

```powershell
python -B run_experiments.py --views R3 --plants 1 --feature-sets color_texture all --fast --group-col group_variety --output-root outputs/experiments_variety_split
```

## Run CNN Baseline

```powershell
python -B run_cnn.py --view R3 --plant 1 --model tiny_cnn --epochs 12 --batch-size 16 --image-size 128 --lr 0.0001 --image-mode raw --split-csv outputs/splits/leaf_nitrogen_concentration_75_15_10/fold_1.csv --fold-id fold_1 --output-dir outputs/cnn/leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4
```

## NUtE Supplemental Evidence Chain (6.11 Corrected)

These runs are not broad model searches. They keep the current NUtE high/low
storyline fixed and add evidence for stability, selective screening,
unseen-variety generalization, interpretability, and error behavior.

Fixed-split high-confidence screening:

```powershell
python -B scripts\analyze_selective_prediction_611.py
```

Repeated leakage-free group split stability:

```powershell
python -B scripts\repeated_group_split_nute_611.py --n-repeats 30
```

Repeated group split + selective prediction:

```powershell
python -B scripts\repeated_selective_prediction_nute_611.py --n-repeats 30
```

Unseen-variety high/low screening + selective prediction:

```powershell
python -B scripts\unseen_variety_binary_selective_nute_611.py --n-repeats 10
```

Feature-group ablation for biological interpretation:

```powershell
python -B scripts\feature_group_ablation_nute_611.py
```

Fixed-split error analysis:

```powershell
python -B scripts\error_analysis_nute_611.py
```

Nitrogen-treatment diagnostic:

```powershell
python -B scripts\nitrogen_treatment_diagnostic_nute_611.py
```

Group-level multi-image score aggregation:

```powershell
python -B scripts\group_level_score_aggregation_nute_611.py
```

Current interpretation:

```text
fixed selective: 40%-50% coverage accuracy about 0.757-0.759
repeated group split: accuracy 0.676 +/- 0.029, AUC 0.689 +/- 0.035, leakage 0
repeated selective: 40%-50% coverage accuracy about 0.700-0.701
unseen-variety binary: accuracy 0.674 +/- 0.024, AUC 0.697 +/- 0.031, leakage 0
unseen-variety selective: 20%-30% coverage accuracy about 0.711-0.712
feature ablation: color features match all_701 accuracy and give higher AUC; shape alone is near random
error analysis: wrong samples are closer to the median threshold; 0N/LN are harder than HN
treatment diagnostic: calibration/per-treatment models do not rescue 0N/LN; HN remains strong
group aggregation: all-views multi-image aggregation approaches but does not beat V10/PL1 single-image baseline
```

Summary document:

```text
SELECTIVE_AND_REPEATED_EVIDENCE_611.md
```

## Generate Report Figures

```powershell
python -B make_report_figures.py
```

## Generate Chinese Report Draft

```powershell
python -B make_final_report.py
```

## Start Full Project Workbench

This keeps `demo_app.py` unchanged and starts the richer presentation app with
overview, single/batch prediction, experiment tables, method notes, and file
references.

```powershell
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
```

Then open:

```text
http://127.0.0.1:8770
```

You can also double-click:

```text
start_full_demo.bat
```

## Train And Run Nitrogen Level Classifier

This keeps the current regression demos unchanged and adds a separate
low/medium/high screening experiment.

Measured leaf nitrogen concentration tertiles:

```powershell
python -B nitrogen_level_classifier.py train --output-dir outputs/nitrogen_level_classifier/r3_pl1_quantile
```

Optimized true concentration level search:

```powershell
python -B optimize_true_nitrogen_levels.py --output-dir outputs/nitrogen_level_classifier/true_level_optimization
python -B optimize_true_nitrogen_levels.py --output-dir outputs/nitrogen_level_classifier/true_level_svc_tuning --feature-sets color color_texture color_vegetation_texture all --models svc_rbf_c05 svc_rbf_c1 svc_rbf_c2 svc_rbf_c3 svc_rbf_c5 svc_rbf_c10
python -B optimize_true_nitrogen_levels_from_regression.py --output-dir outputs/nitrogen_level_classifier/true_level_regression_cutoffs_smoke --feature-sets color color_texture all --models ridge select60_bayesian gradient_boosting tree_vote svr_rbf
python -B ensemble_true_nitrogen_levels.py --output-dir outputs/nitrogen_level_classifier/true_level_svm_ensemble
```

Current optimized true-level result:

```text
R3 / PL1 / validation-selected top-4 SVM hard-vote ensemble:
Accuracy 0.521, balanced accuracy 0.516, Macro-F1 0.513
```

Nitrogen treatment state, mapping `0N/LN/HN` to low/medium/high:

```powershell
python -B nitrogen_level_classifier.py train --label-mode treatment --output-dir outputs/nitrogen_level_classifier/r3_pl1_treatment
```

Run the separate level-classification demo:

```powershell
python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser
```

You can also double-click:

```text
start_level_demo.bat
```

## Start Local Chinese Demo

```powershell
python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser
```

Keep this terminal window open, then open:

```text
http://127.0.0.1:8765
```

Demo default model:

```text
outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib
```

You can also double-click:

```text
start_demo.bat
```

If the browser does not open automatically:

1. Make sure the terminal shows `Demo running at http://127.0.0.1:8765`.
2. Do not close that terminal window while using the demo.
3. Manually paste `http://127.0.0.1:8765` into Chrome or Edge.
4. If port 8765 is occupied, run another port:

```powershell
python -B demo_app.py --host 127.0.0.1 --port 8766
```

Then open:

```text
http://127.0.0.1:8766
```
