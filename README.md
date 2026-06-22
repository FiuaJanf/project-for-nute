# Corn Leaf Nitrogen / NUtE Image Phenotyping Project

## Current GitHub Snapshot

This repository is the cleaned project snapshot for the 6.11 corrected maize leaf image phenotyping project. The current scientific storyline is:

```text
Can standardized maize leaf RGB images support NUtE high/low potential screening?
```

The project is not framed as precise numeric NUtE measurement. The corrected 6.11 results show that single-image continuous regression has limited precision, but the image features contain a useful ranking signal for high/low screening.

Current formal high/low screening result:

```text
Target: NUtE high/low
Data: corrected 6.11 phenotype table
Image route: V10 / PL1 standardized black-background leaf images
Features: hand_701 image features
Split: leakage-free group split
Formal model: select80_svm_linear_c0p1
Test accuracy: 0.687
Test AUC: about 0.728
Leakage count: 0
```

Important files:

```text
BASELINE_MODEL_COMPARISON_611.md
CURRENT_BEST_RESULTS.md
LONGRUN_ACCURACY_BOOST_SUMMARY.md
ACCURACY_BOOST_SUMMARY.md
final_report_draft_611.md
TEAM_PPT_COLLAB_BRIEF_611.md
MODEL_FRAMEWORK_FOR_DRAWING_611.md
PROJECT_FILE_MAP_611.md
```

Data availability:

```text
Raw images, phenotype spreadsheets, trained model files, prediction CSV files,
rendered screenshots, and generated experiment output folders are not included
in the public repository because they belong to the laboratory/course project
data package. The repository is intended to share the code structure, analysis
workflow, and reporting logic without exposing lab-owned data.
```

Run the local demo only after placing approved local model/data files in the
expected private paths:

```powershell
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
```

Large files intentionally not stored in Git:

```text
image/                         # full raw image collection
outputs/                       # complete generated experiment cache
sample_images/                  # real demo leaf images
reports/ and deliverables/       # rendered reports, screenshots, and exports
重复一/ and 重复一.rar          # raw data archive
dist/                          # portable demo packages and zip handoffs
build/                         # PyInstaller intermediate files
_torch_cache/                  # downloaded pretrained model cache
```

Do not present the old pre-6.11 NUtE R2 `0.460` as a current result. It is historical/superseded after the 6.11 phenotype correction.

## Historical README Notes
This project predicts corn leaf nitrogen traits from standardized black-background
leaf images. The current application-demo target is:

```text
Leaf nitrogen concentration
```

The recommended research-reporting target is now:

```text
NUtE
```

The project should be framed as a comparison of whether leaf images better
predict `Leaf nitrogen concentration`, `TotalN`, or nitrogen utilization
efficiency `NUtE`. Current results support using `NUtE` as the main scientific
story, while keeping leaf nitrogen concentration as the field-diagnosis demo.

The code auto-detects the most complete phenotype workbook, so the default
phenotype file should be:

```text
表型数据最终版.xlsx
```

## Recommended Entry Points

```powershell
python check_dataset.py
python run_experiments.py --views R1 R3 V5 V10 --plants 1 2 --fast --output-root outputs/experiments
python run_experiments.py --views R3 --plants 1 --feature-sets color vegetation shape texture color_vegetation color_shape color_texture all --fast --output-root outputs/experiments_ablation
python make_splits.py --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed --output-dir outputs/splits/leaf_nitrogen_concentration_75_15_10
python run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --fast --features-csv outputs/experiments/leaf_nitrogen_concentration/_feature_cache/features__view_r3__plant_1__limit_all__seed_42.csv --output-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration
python run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote
python train_final_model.py --view R3 --plant 1 --feature-set all --model-name hybrid_vote --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-dir outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote
python analyze_predictions.py --fold-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration/view_r3__plant_1__feature_all --output-dir outputs/analysis/leaf_nitrogen_r3_pl1_all_ensemble
python run_group_aggregate_folds.py --feature-set all --fast --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --feature-cache-dir outputs/experiments/leaf_nitrogen_concentration/_feature_cache --output-root outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants
python make_splits.py --target NUtE --output-dir outputs/splits/nute_6_11_75_15_10 --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed
python run_split_folds.py --target NUtE --splits-dir outputs/splits/nute_6_11_75_15_10 --view V10 --plant 1 --feature-set all --features-csv outputs/target_probe/nute_v10_pl1_enhanced_global_selection/_feature_cache/features__view_v10__plant_1__seed_42.csv --fast --output-root outputs/target_probe/nute_611_v10_pl1_5fold_fast
python scripts/nute_unseen_variety_check.py --include-baselines --n-repeats 10
python optimize_group_regression_refit_nitrogen.py --target NUtE --k-values 80,160,320,600 --tree-estimators 80 --output-dir outputs/target_probe/group_nute_refit_enriched_unet_t052
python run_cnn.py --view R3 --plant 1 --model tiny_cnn --epochs 12 --batch-size 16 --image-size 128 --lr 0.0001 --image-mode raw --split-csv outputs/splits/leaf_nitrogen_concentration_75_15_10/fold_1.csv --fold-id fold_1 --output-dir outputs/cnn/leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4
python predict_image.py --model-bundle outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote/model_bundle.joblib image/R3/重复一/2024_XY_R1_HN_P001_R3_PL1.png
python make_report_figures.py
python make_final_report.py
python demo_app.py
```

`Untitled-1.py` is kept as a complete single-file version because it was the
original IDE entry file.

## What The Code Does

1. Finds and reads the phenotype workbook.
2. Scans image files under `image/`.
3. Parses filename fields such as `plot_id`, `rep`, `nitrogen`, `view`, and `plant`.
4. Matches images and phenotype rows by `plot_id + rep + nitrogen`.
5. Builds a leaf foreground mask from the black background.
6. Extracts color, shape, texture, and vegetation-index features.
7. Trains regression baselines.
8. Saves metrics, predictions, plots, and model files.

## Current Data Columns

The final workbook includes:

```text
Leaf nitrogen concentration
Stem nitrogen concentration
Grain nitrogen concentration
Leaf biomass
Stem biomass
Grain biomass
Total plant biomass
Leaf nitrogen content
Stem nitrogen content
Grain nitrogen content
TotalN
NUtE
```

By default, the project predicts `Leaf nitrogen concentration`. To train another
target, pass `--target`, for example:

```powershell
python run_baseline.py --target "TotalN" --view R3 --plant 1 --fast
python extract_v10_features.py --view V10 --plant 1 --output-dir outputs/target_probe/nute_v10_pl1_enhanced_global_selection
python run_split_folds.py --target NUtE --splits-dir outputs/splits/nute_6_11_75_15_10 --view V10 --plant 1 --feature-set all --features-csv outputs/target_probe/nute_v10_pl1_enhanced_global_selection/_feature_cache/features__view_v10__plant_1__seed_42.csv --fast --output-root outputs/target_probe/nute_611_v10_pl1_5fold_fast
python run_baseline.py --target "Stem nitrogen concentration" --view R3 --plant 1 --fast
```

## Current Main Result

Current research direction:

```text
Scientific target = NUtE
Question = Can standardized maize leaf RGB images predict nitrogen utilization efficiency?
Phenotype correction = TotalN / NUtE now use 表型数据（6.11）(1).xlsx
Current single-image NUtE result = V10/PL1 enhanced features + extra_trees, RMSE 6.565, R2 0.188
Strict unseen-variety NUtE stress test = RMSE 6.371, R2 0.170, Pearson 0.419, zero leakage overlap
Strict group-level NUtE result with U-Net = RMSE 6.422, R2 0.212
Corrected TotalN comparison = RMSE 0.798, R2 0.244
```

See:

```text
PHENOTYPE_611_AUDIT.md
NUTE_RESEARCH_DIRECTION.md
CURRENT_BEST_RESULTS.md
```

Current application-demo result:

Current strongest view/plant:

```text
R3 / PL1
```

Current enhanced fixed-test five-fold result:

```text
feature_set = enhanced all
model pool = stable tree models + BayesianRidge + hybrid_vote
RMSE = 0.224
R2 = 0.190
```

Hybrid five-fold ensemble:

```text
RMSE = 0.222
R2 = 0.201
```

Current calibrated single-image demo ensemble:

```text
RMSE = 0.221
R2 = 0.207
```

Updated group-level continuous regression using the latest enriched group
feature path:

```text
all views/plants, cross-view features, enhanced R3/PL1, validation-selected refit
RMSE = 0.217
R2 = 0.238
```

This group-level model requires multiple images from the same biological group,
so the single-image upload demo still uses the calibrated fold ensemble.

Previous fixed-test five-fold result:

```text
feature_set = all
RMSE = 0.228
R2 = 0.159
```

Best single-split feature subset:

```text
feature_set = color_texture
RMSE = 0.224
R2 = 0.258
```

Five-fold ensemble:

```text
RMSE = 0.226
R2 = 0.172
```

Multi-image aggregate enhanced mode:

```text
all views/plants, all features
RMSE = 0.225
R2 = 0.182
```

Final local demo model:

```text
outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote/model_bundle.joblib
```

CNN comparison baseline:

```text
TinyCNN / R3 / PL1 / fold_1 / raw 128
RMSE = 0.238
R2 = 0.085
```

Full results are in:

```text
EXPERIMENT_RESULTS.md
reports/final_report_draft.md
```

## Project Files

```text
check_dataset.py                    Check image/label matching
run_baseline.py                     Train one traditional ML baseline
run_experiments.py                  Run view/plant or feature experiments
make_splits.py                      Create leakage-safe train/val/test fold CSVs
run_split_folds.py                  Train and evaluate on precomputed fold CSVs
analyze_predictions.py              Residual analysis and five-fold prediction ensemble
run_group_aggregate_folds.py        Multi-image aggregate five-fold experiment
run_cnn.py                          Train one CNN image-regression baseline
predict_image.py                    Predict new image(s) with a saved model
demo_app.py                         Local browser upload/prediction demo
make_final_report.py                Chinese report draft generator
RUN_COMMANDS.md                     Command cheat sheet

corn_nitrogen_ai/metadata.py        Dataset scanning and label matching
corn_nitrogen_ai/features.py        Image mask and feature extraction
corn_nitrogen_ai/splits.py          Leakage-safe split generation
corn_nitrogen_ai/train_ml.py        Traditional ML baseline training
corn_nitrogen_ai/run_experiments.py Batch experiment runner
corn_nitrogen_ai/run_split_folds.py Five-fold train/val/test runner
corn_nitrogen_ai/analyze_predictions.py Residual and ensemble analysis
corn_nitrogen_ai/train_group_aggregate.py Multi-image aggregate model
corn_nitrogen_ai/run_group_aggregate_folds.py Multi-image aggregate runner
corn_nitrogen_ai/train_cnn.py       CNN baseline
corn_nitrogen_ai/predict.py         Prediction helper
```
