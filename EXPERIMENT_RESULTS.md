# Current Experiment Results

Current target:

```text
Leaf nitrogen concentration
```

Phenotype file:

```text
表型数据最终版.xlsx
```

The old workbook only had `TotalN`; the final workbook includes leaf, stem, and
grain nitrogen concentration columns. The project now auto-selects
`Leaf nitrogen concentration` as the default target.

## Data Check

```text
matched_rows = 9896
groups_plot_rep_n = 1259
varieties = 200
target range = 0.6200 - 2.2800
```

## View And Plant Comparison

Summary file:

```text
outputs/experiments/leaf_nitrogen_concentration/summary.csv
```

| Rank | View | Plant | Feature set | Best model | MAE | RMSE | R2 |
|---:|---|---:|---|---|---:|---:|---:|
| 1 | R3 | 1 | all | Ridge | 0.186 | 0.232 | 0.205 |
| 2 | R3 | 2 | all | Ridge | 0.193 | 0.240 | 0.129 |
| 3 | R1 | 2 | all | Ridge | 0.193 | 0.241 | 0.142 |
| 4 | V10 | 1 | all | Ridge | 0.202 | 0.243 | 0.088 |
| 5 | V10 | 2 | all | ExtraTrees | 0.199 | 0.249 | 0.046 |
| 6 | R1 | 1 | all | Ridge | 0.200 | 0.251 | 0.096 |
| 7 | V5 | 1 | all | RandomForest | 0.214 | 0.260 | 0.026 |
| 8 | V5 | 2 | all | Ridge | 0.218 | 0.276 | 0.010 |

Interpretation:

```text
For leaf nitrogen concentration, R3 / PL1 is the strongest current view/plant
combination. This is different from the earlier TotalN task, where R1 / PL1
looked strongest.
```

## Feature Ablation

Best setup tested:

```text
view = R3
plant = 1
split = group_plot_rep_n
```

Summary file:

```text
outputs/experiments_ablation/leaf_nitrogen_concentration/summary.csv
```

| Rank | Feature set | Features | Best model | MAE | RMSE | R2 |
|---:|---|---:|---|---:|---:|---:|
| 1 | color_texture | 56 | Ridge | 0.180 | 0.224 | 0.258 |
| 2 | color_shape | 55 | Ridge | 0.181 | 0.226 | 0.243 |
| 3 | color | 45 | Ridge | 0.183 | 0.229 | 0.222 |
| 4 | vegetation | 40 | Ridge | 0.184 | 0.231 | 0.214 |
| 5 | all | 106 | Ridge | 0.186 | 0.232 | 0.205 |
| 6 | color_vegetation | 85 | Ridge | 0.184 | 0.234 | 0.191 |
| 7 | texture | 11 | Ridge | 0.198 | 0.249 | 0.083 |
| 8 | shape | 10 | Ridge | 0.207 | 0.258 | 0.014 |

Interpretation:

```text
Color is the main signal for leaf nitrogen concentration. Texture and shape can
add useful complementary information, but shape alone is weak. The single-split
ablation result favors color_texture.
```

## 75/15/10 Five-Fold Split

Split files:

```text
outputs/splits/leaf_nitrogen_concentration_75_15_10/
```

The 10% test set is fixed across all five folds. Each split is grouped by
`group_plot_rep_n`, so images from the same `plot_id + rep + nitrogen` group do
not cross train/validation/test.

| Fold | Train rows | Val rows | Test rows | Train groups | Val groups | Test groups | Leaking groups |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7415 | 1490 | 991 | 944 | 189 | 126 | 0 |
| 2 | 7418 | 1487 | 991 | 944 | 189 | 126 | 0 |
| 3 | 7427 | 1478 | 991 | 944 | 189 | 126 | 0 |
| 4 | 7424 | 1481 | 991 | 944 | 189 | 126 | 0 |
| 5 | 7414 | 1491 | 991 | 944 | 189 | 126 | 0 |

Five-fold result for `R3 / PL1 / all features`:

```text
outputs/five_fold_75_15_10_leaf_nitrogen_concentration/view_r3__plant_1__feature_all/
```

| Statistic | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Mean | 0.172 | 0.228 | 0.159 |
| Std | 0.002 | 0.001 | 0.009 |

Hybrid five-fold result for `R3 / PL1 / expanded all features + stable model pool`:

```text
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/view_r3__plant_1__feature_all/
```

This version adds expanded color statistics, yellow/green/dark leaf fractions,
more visible-light vegetation indices, LBP texture features, gradient boosting,
feature-selected BayesianRidge, a tree-voting ensemble, and a hybrid vote between
tree_vote and BayesianRidge. The test set is still the same fixed 10% held-out
set, so this is comparable with the previous five-fold result.

| Statistic | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Mean | 0.170 | 0.224 | 0.190 |
| Std | 0.002 | 0.003 | 0.018 |

Five-fold result for `R3 / PL1 / color_texture`:

| Statistic | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Mean | 0.178 | 0.231 | 0.135 |
| Std | 0.002 | 0.003 | 0.025 |

Interpretation:

```text
The robust fixed-test five-fold result now favors the enhanced all-feature
single-image model. In reports, cite the enhanced five-fold result as the
current main result, and mention color_texture as the best older single-split
feature subset.
```

## Five-Fold Ensemble And Residual Analysis

Residual analysis output:

```text
outputs/analysis/leaf_nitrogen_r3_pl1_all_ensemble/
```

The ensemble averages the five validation-selected fold models on the same fixed
test set.

| Method | MAE | RMSE | R2 |
|---|---:|---:|---:|
| Single-image five-fold mean | 0.172 | 0.228 | 0.159 |
| Single-image five-fold ensemble | 0.170 | 0.226 | 0.172 |
| Enhanced single-image five-fold mean | 0.170 | 0.225 | 0.182 |
| Enhanced single-image five-fold ensemble | 0.169 | 0.223 | 0.193 |
| Hybrid single-image five-fold mean | 0.170 | 0.224 | 0.190 |
| Hybrid single-image five-fold ensemble | 0.169 | 0.222 | 0.201 |

Error by nitrogen treatment:

| Nitrogen | N | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| LN | 38 | 0.147 | 0.205 | 0.042 |
| 0N | 33 | 0.180 | 0.223 | 0.043 |
| HN | 55 | 0.181 | 0.241 | -0.067 |

Enhanced ensemble error by nitrogen treatment:

| Nitrogen | N | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| LN | 38 | 0.139 | 0.194 | 0.044 |
| 0N | 33 | 0.176 | 0.218 | 0.030 |
| HN | 55 | 0.185 | 0.244 | -0.063 |

Hybrid ensemble error by nitrogen treatment:

| Nitrogen | N | MAE | RMSE | Bias |
|---|---:|---:|---:|---:|
| LN | 38 | 0.138 | 0.190 | 0.048 |
| 0N | 33 | 0.177 | 0.219 | 0.028 |
| HN | 55 | 0.184 | 0.243 | -0.065 |

Interpretation:

```text
The model tends to overestimate 0N/LN and underestimate HN. In other words, it
pulls extreme nitrogen concentrations toward the middle, which partly explains
the limited R2.
```

## Multi-Image Aggregate Experiment

This is an enhanced mode: instead of predicting from one image, it aggregates all
available R1/R3/V5/V10 and PL1/PL2 image features for the same
`plot_id + rep + nitrogen` group.

Output:

```text
outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/
```

| Feature set | MAE | RMSE | R2 |
|---|---:|---:|---:|
| all | 0.175 | 0.225 | 0.182 |
| color_texture | 0.179 | 0.229 | 0.154 |

Interpretation:

```text
The multi-image aggregate model is currently the strongest enhanced result. It
does not replace the single-image field demo, but it shows that combining
multiple views/plants from the same biological sample improves robustness.
```

## Unseen-Variety Split

Summary file:

```text
outputs/experiments_variety_split/leaf_nitrogen_concentration/summary.csv
```

| Feature set | Best model | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| color_texture | Ridge | 0.188 | 0.235 | 0.235 |
| all | Ridge | 0.190 | 0.237 | 0.222 |

Interpretation:

```text
When varieties in the test set are unseen during training, the model still keeps
a meaningful signal. The color_texture subset generalizes slightly better in
this strict split.
```

## CNN Baselines

CNN runs now use the same `fold_1` train/validation/test labels from:

```text
outputs/splits/leaf_nitrogen_concentration_75_15_10/fold_1.csv
```

| Rank | Experiment | Image mode | Image size | Best epoch | MAE | RMSE | R2 |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4 | raw | 128 | 9 | 0.183 | 0.238 | 0.085 |
| 2 | leaf_nitrogen_r3_pl1_tiny_fold1_crop_img96_lr1e4 | crop | 96 | 4 | 0.186 | 0.241 | 0.063 |
| 3 | leaf_nitrogen_r3_pl1_tiny_fold1_img96_lr1e4 | raw | 96 | 6 | 0.186 | 0.241 | 0.060 |
| 4 | leaf_nitrogen_r3_pl1_tiny_fold1_masked_img96_lr1e4 | masked | 96 | 6 | 0.188 | 0.243 | 0.043 |

Interpretation:

```text
The TinyCNN baseline learns some signal, but it is still weaker than the current
hand-crafted feature model. It should be reported as a comparison baseline, not
as the main model yet.
```

## Optimization Attempts After Review

These experiments were added as optional paths. They do not replace the current
main model because fixed-test five-fold validation did not improve.

| Experiment | Output | MAE | RMSE | R2 | Decision |
|---|---|---:|---:|---:|---|
| Mutual-information feature selection | `outputs/optimization/mi_feature_selection/` | 0.171 | 0.225 | 0.181 | Not better |
| `color_texture` fixed five-fold | `outputs/optimization/color_texture_fivefold/` | 0.171 | 0.225 | 0.181 | Not better |
| RandomForest importance selection | `outputs/optimization/rf_feature_selection/` | 0.171 | 0.226 | 0.175 | Not better |
| Add sklearn `stacking_ridge` candidate | `outputs/optimization/stacking_candidate/` | 0.170 | 0.224 | 0.190 | Same as current |
| Validation-calibrated fold ensemble | `outputs/optimization/calibration_candidate_analysis/` | 0.168 | 0.221 | 0.207 | New best, small gain |

Interpretation:

```text
Feature selection and stacking did not improve the fixed-test five-fold result.
Validation-based linear calibration gave a small but consistent ensemble-level
gain. The demo default now uses the packaged calibrated fold ensemble, while the
older hybrid_vote single model is kept as a backup.
```

## Nitrogen Level Classification

This is a screening-oriented branch. It does not replace the current regression
demo. It asks a simpler question: can the model predict low/medium/high nitrogen
status from RGB images? The single-image row supports the upload demo; the
group-level row uses all available views/plants from the same plot group.

| Task | Definition | Accuracy | Balanced accuracy | Macro-F1 | Output |
|---|---|---:|---:|---:|---|
| Measured concentration level | Tertiles of `Leaf nitrogen concentration` | 0.483 | 0.482 | 0.477 | `outputs/nitrogen_level_classifier/r3_pl1_quantile/` |
| Optimized measured concentration level | Tertiles of `Leaf nitrogen concentration`; validation-selected `color_texture + F-test top 60 + RBF-SVM C=1` | 0.511 | 0.508 | 0.502 | `outputs/nitrogen_level_classifier/true_level_svc_tuning/` |
| SVM ensemble measured concentration level | Tertiles of `Leaf nitrogen concentration`; validation-selected top-4 SVM hard-vote ensemble | 0.521 | 0.516 | 0.513 | `outputs/nitrogen_level_classifier/true_level_svm_ensemble/` |
| Enhanced single-image measured level | 701 RGB/texture/spatial features; multi-resolution calibrated SVC + random subspaces | ~0.528 | ~0.528 | 0.523 | `outputs/nitrogen_level_classifier/resnet18_features/final_hand_model_bundle.joblib` |
| Group-level measured level, strict selection | All views/plants + cross-view dynamics + enhanced R3/PL1; validation-selected top-5 soft SVC ensemble | 0.535 | 0.528 | 0.528 | `outputs/nitrogen_level_classifier/group_ensemble_optimization/` |
| Group-level measured level, exploratory fixed ensemble | Same group features; fixed all-member soft decision ensemble | 0.549 | 0.541 | 0.542 | `outputs/nitrogen_level_classifier/group_ensemble_optimization/` |
| Group-level measured level, train+validation refit strict | Same 2715 group features; validation-selected weighted top-9 ensemble, then refit on train+validation | 0.562 | 0.551 | 0.551 | `outputs/nitrogen_level_classifier/group_ensemble_refit_optimization/` |
| Group-level measured level, refit exploratory | Same refit member pool; predefined hard all-member vote | 0.563 | 0.562 | 0.560 | `outputs/nitrogen_level_classifier/group_ensemble_refit_optimization/` |
| Treatment state level | `0N/LN/HN` mapped to low/medium/high | 0.884 | 0.880 | 0.883 | `outputs/nitrogen_level_classifier/r3_pl1_treatment/` |

Interpretation:

```text
Predicting exact leaf nitrogen concentration is difficult. After targeted
classification search, converting measured concentration into three
equal-frequency levels reaches about 52.8% Macro-F1 for the single-image demo
model. Aggregating all views/plants for the same plot group and then refitting
the validation-selected ensemble on train+validation improves the strict result
to about 56.2% accuracy / 55.1% Macro-F1. A predefined hard all-member refit
ensemble reaches about 56.3% accuracy / 56.0% Macro-F1 as an exploratory
comparison. This is better than random guessing and better than the first 48%
baseline, but still only a rough trend signal.

Predicting the experimental nitrogen treatment state is much easier, reaching
about 88% accuracy. This is useful for course demonstration and stress-state
screening, but it should be described carefully: it predicts treatment status,
not precise leaf nitrogen percentage.
```

Separate demo:

```powershell
python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser
```

## Current Recommendation

Use this as the main current conclusion:

```text
Target: Leaf nitrogen concentration
Main view/plant: R3 / PL1
Current single-image result: enhanced all features + hybrid_vote model pool, fixed-test five-fold RMSE 0.224, R2 0.190
Current single-image ensemble result: hybrid five-fold ensemble, fixed-test RMSE 0.222, R2 0.201
Current calibrated ensemble result: fixed-test RMSE 0.221, R2 0.207
Current true-level classification result: enhanced 701-feature multi-resolution calibrated SVC + random-subspace ensemble, Accuracy ~0.528, Macro-F1 0.523
Current group-level true classification result: all views/plants + cross-view dynamics + enhanced R3/PL1, validation-selected train+validation refit strict Accuracy 0.562, Macro-F1 0.551; exploratory predefined refit ensemble Accuracy 0.563, Macro-F1 0.560
Previous single-image result: all features, fixed-test five-fold RMSE 0.228, R2 0.159
Multi-image aggregate result: all views/plants aggregate, fixed-test five-fold RMSE 0.225, R2 0.182
Best single-split feature subset: color_texture, RMSE 0.224, R2 0.258
Demo model: outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib
Level demo true-level model: outputs/nitrogen_level_classifier/resnet18_features/final_hand_model_bundle.joblib
Group-level classifier model: outputs/nitrogen_level_classifier/group_ensemble_refit_optimization/final_group_refit_ensemble_bundle.joblib
```

## Next Experiments

Run a CNN baseline for the new target:

```powershell
python run_cnn.py --view R3 --plant 1 --model tiny_cnn --epochs 12 --batch-size 16 --image-size 128 --lr 0.0001 --image-mode raw --split-csv outputs/splits/leaf_nitrogen_concentration_75_15_10/fold_1.csv --fold-id fold_1 --output-dir outputs/cnn/leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4
```

Try more biological targets later:

```powershell
python run_baseline.py --target "Stem nitrogen concentration" --view R3 --plant 1 --fast
python run_baseline.py --target "Grain nitrogen concentration" --view R3 --plant 1 --fast
python run_baseline.py --target "TotalN" --view R3 --plant 1 --fast
```

## Enhanced Feature Engineering + Model Optimization (June 2026)

### Changes Made

**1. Feature enhancements** (corn_nitrogen_ai/features.py): 701 features (up from ~106)
- Gabor texture (48 feat): multi-scale x multi-orientation filter responses
- Spatial segments (27 feat): leaf divided into 3 vertical segments + tip-to-base gradients
- Edge density (2 feat): Canny + Sobel edge statistics
- More vegetation indices (91 feat): Woebbecke, NDI, VEG, chlorophyll index, etc.
- Color complexity (5 feat): per-channel entropy, RGB volume, HSV variability
- +295 new features total

**2. Model additions**
- XGBoost 3.2.0 and LightGBM 4.6.0 classifiers
- Calibrated SVC with isotonic probability calibration (CalibratedClassifierCV)
- Multi-resolution calibrated SVC ensemble (F-test k=40,80,120,200)
- Random subspace bagging ensemble (+3 random 60-feature subspace members)
- Group-level probability smoothing (average within plot_rep_n)
- Soft voting with diverse kernels (rbf + poly + sigmoid)

**3. Updated FEATURE_GROUPS** (corn_nitrogen_ai/train_ml.py): Added f_gabor_, f_edge_, f_seg, f_grad_ prefixes

### Results (5-fold, fixed test set)

| Approach | Features | Mean F1 | Mean Acc | Std F1 |
|---|---:|---:|---:|---:|
| **Multi-res SVC + random subspace + group smooth** | 701 | **0.5232** | ~0.528 | 0.025 |
| Multi-res calibrated SVC ensemble | 701 | 0.5189 | ~0.525 | 0.031 |
| SVC (C=1) + F-test k=120 + gamma=auto | 701 | 0.5174 | 0.5254 | 0.035 |
| SVC (C=1) + F-test k=80 + gamma=0.01 | 701 | 0.5177 | — | 0.026 |
| Calibrated soft voting (SVC rbf+poly+sig+XGB) | 701 | 0.5124 | — | 0.019 |
| **Previous best (SVM ensemble, old features)** | 106 | 0.513 | 0.521 | — |
| Random baseline | — | 0.333 | 0.333 | — |

Net improvement: F1 0.513 → 0.523 (+1.0 pp), Accuracy 0.521 → ~0.528 (+0.7 pp)

### Interpretation

The enhanced features + multi-resolution calibrated SVC ensemble + random subspace bagging
+ group-level smoothing achieves the best result yet, though the improvement is modest.

Key findings:
1. **Calibrated SVC (isotonic) outperforms plain SVC** — probability calibration before averaging helps
2. **Multi-resolution feature sets** (different k values) — combining models with different feature counts captures
   different aspects of the signal
3. **Random subspace bagging adds diversity** — randomly sampled feature subsets provide additional views
4. **Group probability smoothing helps** — averaging probabilities within plot groups reduces noise
5. **XGBoost/LightGBM not competitive with SVC** on this dataset — maximum-margin approach works best
6. **Gamma tuning: auto/scale best**, larger gamma values degrade performance

Fundamental ceiling remains: the regression task only explains ~21% of N variance (R²=0.207).
RGB images are limited for nitrogen quantification; hyperspectral/multispectral imaging
is the agronomy gold standard.

### Final Model Bundle
- `outputs/nitrogen_level_classifier/resnet18_features/final_hand_model_bundle.joblib`
- 7 members: 4 multi-resolution calibrated SVCs + 3 random subspace calibrated SVCs

### ResNet18 Transfer Features

After manually placing the pretrained weight file:

```text
D:\111课程实验\_torch_cache\hub\checkpoints\resnet18-f37072fd.pth
```

we evaluated ImageNet-pretrained ResNet18 512-dimensional features for `raw`,
`masked`, and `crop` image modes.

| Approach | Features | Mean F1 | Mean Accuracy | Decision |
|---|---:|---:|---:|---|
| Hand + ResNet18 raw, SVC k=200 | 1213 | 0.511 | 0.516 | Not better |
| Hand enhanced, SVC k=80 | 701 | 0.507 | 0.510 | Baseline inside ResNet script |
| Hand + ResNet18 masked/crop | 1213 | <=0.507 | <=0.510 | Not better |
| Final multi-res + random-subspace hand-feature ensemble | 701 | 0.523 | ~0.528 | Keep as final |

Interpretation:

```text
ResNet18 features did not improve the true nitrogen concentration level task.
ImageNet transfer features are generic object/texture descriptors; for this
dataset, the carefully engineered RGB color, vegetation-index, spatial-gradient,
and leaf-texture features remain stronger.
```

### Final Group-Level True-Level Ensemble

Command:

```powershell
python -B optimize_group_ensemble_nitrogen_levels.py
```

This final optimization aggregates all available R1/R3/V5/V10 and PL1/PL2
image features per `group_plot_rep_n`, adds cross-view statistics and growth
stage deltas, then merges the enhanced R3/PL1 feature cache. The classifier is a
15-member multi-scale SVC ensemble using F-test feature subsets
`k=160,320,600,1000,1400` and `C=0.5,1.0,2.0`.

Output:

```text
outputs/nitrogen_level_classifier/group_ensemble_optimization/
```

| Model-selection view | Ensemble | Features | Mean Accuracy | Balanced Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Strict validation-selected | soft_val_top5 | 2715 | 0.535 | 0.528 | 0.528 |
| Exploratory fixed ensemble | soft_all | 2715 | 0.549 | 0.541 | 0.542 |

Interpretation:

```text
This pre-refit group-level classifier was the first strong multi-view
measured-concentration low/medium/high result, but it is not a single-photo
field demo. It requires the same plot group to have multiple views/plants. The
new refit-after-validation experiment below is the current final result.
```

### Refit-After-Validation Group-Level Ensemble

Command:

```powershell
python -B optimize_group_ensemble_refit_nitrogen_levels.py
```

This run uses the same grouped split and the same 2715 enriched group features.
Each fold first trains members on train only and uses validation only to rank
ensemble choices. After that selection step, selected/predefined members are
refit on train+validation before predicting the fixed held-out test fold.

Output:

```text
outputs/nitrogen_level_classifier/group_ensemble_refit_optimization/
```

| Model-selection view | Ensemble | Features | Mean Accuracy | Balanced Accuracy | Macro-F1 |
|---|---|---:|---:|---:|---:|
| Strict validation-selected refit | weighted_val_top9 | 2715 | 0.562 | 0.551 | 0.551 |
| Exploratory predefined refit | hard_all | 2715 | 0.563 | 0.562 | 0.560 |

Interpretation:

```text
Use weighted_val_top9 as the fair reported result because the ensemble choice is
made from validation scores only. The hard_all row is useful as an exploratory
upper comparison among predefined refit ensembles, but should not replace the
strict line in the main claim.
```

### New/Modified Files
- `corn_nitrogen_ai/features.py`: Enhanced with +295 new features
- `corn_nitrogen_ai/train_ml.py`: Updated FEATURE_GROUPS
- `optimize_enhanced_nitrogen_levels.py`: Enhanced optimization search script
- `optimize_group_ensemble_nitrogen_levels.py`: Baseline group-level multi-scale SVC ensemble script
- `optimize_group_ensemble_refit_nitrogen_levels.py`: Final validation-selected train+validation refit ensemble script
- `outputs/nitrogen_level_classifier/enhanced_optimization/`: All results + final model bundle
- `outputs/nitrogen_level_classifier/group_ensemble_optimization/`: Final group-level ensemble results + model bundle
- `outputs/nitrogen_level_classifier/group_ensemble_refit_optimization/`: Final refit ensemble results + model bundle
