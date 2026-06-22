# NUtE Accuracy Boost Exploratory Experiments (6.11 corrected)

Status: exploratory / additional experiment. This file does not replace the formal corrected 6.11 reporting results.

## 1. Baseline Recheck

- Test accuracy: `0.687`
- Test balanced accuracy: `0.691`
- Test AUC: `0.727`
- Train-val AUC gap: `0.071`
- Leaking group count: `0`

The baseline recheck matches the current corrected high/low storyline, so additional exploration continued.

## 2. Model Search

| model | val_roc_auc | val_accuracy | val_balanced_accuracy | test_roc_auc | test_accuracy | train_val_auc_gap |
| --- | --- | --- | --- | --- | --- | --- |
| xgboost_small_regularized | 0.679 | 0.636 | 0.636 | 0.703 | 0.640 | 0.292 |
| lightgbm_small_regularized | 0.678 | 0.635 | 0.634 | 0.699 | 0.647 | 0.322 |
| extra_trees_500_mf_sqrt_leaf1 | 0.676 | 0.650 | 0.650 | 0.723 | 0.661 | 0.324 |
| catboost_small_regularized | 0.676 | 0.643 | 0.643 | 0.710 | 0.665 | 0.178 |
| extra_trees_800_mf025_leaf3 | 0.675 | 0.645 | 0.645 | 0.718 | 0.661 | 0.325 |
| random_forest_600_sqrt_leaf3 | 0.675 | 0.648 | 0.648 | 0.721 | 0.655 | 0.325 |
| hist_gbdt_lr015_leaf7 | 0.673 | 0.652 | 0.652 | 0.695 | 0.644 | 0.272 |
| extra_trees_800_mf040_leaf1 | 0.672 | 0.638 | 0.638 | 0.701 | 0.644 | 0.328 |
| random_forest_600_sqrt_leaf1 | 0.671 | 0.641 | 0.641 | 0.710 | 0.639 | 0.329 |
| hist_gbdt_lr025_leaf15 | 0.666 | 0.628 | 0.628 | 0.695 | 0.647 | 0.334 |
| select200_svm_linear_c0p05 | 0.662 | 0.655 | 0.655 | 0.706 | 0.676 | 0.105 |
| gradient_boosting_shallow | 0.661 | 0.629 | 0.629 | 0.688 | 0.637 | 0.246 |

Validation-selected best candidate:

- Model: `select200_svm_linear_c0p05`
- Validation AUC: `0.662`
- Test accuracy: `0.676`
- Test AUC: `0.706`
- Train-val AUC gap: `0.105`
- Delta vs baseline test accuracy: `-0.011`
- Delta vs baseline test AUC: `-0.021`

Skipped optional packages:

- None.

## 3. Feature Selection / Dimensionality

| model | val_roc_auc | val_accuracy | test_roc_auc | test_accuracy | train_val_auc_gap | top_features |
| --- | --- | --- | --- | --- | --- | --- |
| top200_svm_linear | 0.659 | 0.648 | 0.700 | 0.661 | 0.113 | f_index_g_ratio_skew;f_index_green_red_ratio_std;f_index_exg_max;f_index_veg_max;f_index_chlorophyll_index_std;f_lab_b_lab_max;f_index_green_minus_blue_max;f_index_green_minus_blue_std;f_lab_b_lab_std;f_index_exg_std;f_index_chlorophyll_index_max;f_lab_b_lab_cv;f_index_veg_std;f_color_high_saturation_fraction;f_hsv_s_mean |
| top100_svm_linear | 0.658 | 0.654 | 0.724 | 0.687 | 0.072 | f_index_g_ratio_skew;f_index_green_red_ratio_std;f_index_exg_max;f_index_veg_max;f_index_chlorophyll_index_std;f_lab_b_lab_max;f_index_green_minus_blue_max;f_index_green_minus_blue_std;f_lab_b_lab_std;f_index_exg_std;f_index_chlorophyll_index_max;f_lab_b_lab_cv;f_index_veg_std;f_color_high_saturation_fraction;f_hsv_s_mean |
| top100_logistic | 0.656 | 0.631 | 0.720 | 0.666 | 0.087 | f_index_g_ratio_skew;f_index_green_red_ratio_std;f_index_exg_max;f_index_veg_max;f_index_chlorophyll_index_std;f_lab_b_lab_max;f_index_green_minus_blue_max;f_index_green_minus_blue_std;f_lab_b_lab_std;f_index_exg_std;f_index_chlorophyll_index_max;f_lab_b_lab_cv;f_index_veg_std;f_color_high_saturation_fraction;f_hsv_s_mean |
| pca50_logistic | 0.656 | 0.630 | 0.670 | 0.608 | 0.105 |  |
| full_select80_svm_linear | 0.656 | 0.653 | 0.728 | 0.687 | 0.066 |  |
| top200_logistic | 0.656 | 0.616 | 0.689 | 0.637 | 0.131 | f_index_g_ratio_skew;f_index_green_red_ratio_std;f_index_exg_max;f_index_veg_max;f_index_chlorophyll_index_std;f_lab_b_lab_max;f_index_green_minus_blue_max;f_index_green_minus_blue_std;f_lab_b_lab_std;f_index_exg_std;f_index_chlorophyll_index_max;f_lab_b_lab_cv;f_index_veg_std;f_color_high_saturation_fraction;f_hsv_s_mean |
| variance_svm_linear | 0.655 | 0.654 | 0.717 | 0.687 | 0.082 |  |
| top50_svm_linear | 0.653 | 0.657 | 0.729 | 0.687 | 0.057 | f_index_g_ratio_skew;f_index_green_red_ratio_std;f_index_exg_max;f_index_veg_max;f_index_chlorophyll_index_std;f_lab_b_lab_max;f_index_green_minus_blue_max;f_index_green_minus_blue_std;f_lab_b_lab_std;f_index_exg_std;f_index_chlorophyll_index_max;f_lab_b_lab_cv;f_index_veg_std;f_color_high_saturation_fraction;f_hsv_s_mean |

## 4. Extreme High/Low Screening

| task | model | tail_fraction_per_side | coverage | val_roc_auc | test_roc_auc | test_accuracy | test_n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tail25 | select200_svm_linear_c0p05 | 0.250 | 1.000 | 0.733 | 0.738 | 0.730 | 57.000 |
| tail30 | select200_svm_linear_c0p05 | 0.300 | 1.000 | 0.746 | 0.727 | 0.729 | 74.600 |
| tail40 | select200_svm_linear_c0p05 | 0.400 | 1.000 | 0.711 | 0.729 | 0.694 | 94.200 |
| tail50 | select200_svm_linear_c0p05 | 0.500 | 1.000 | 0.662 | 0.706 | 0.676 | 124.000 |

Extreme screening changes the task and must be reported with coverage. It should not be mixed with all-sample accuracy.

## 5. Selective Prediction

| target_coverage | coverage | accuracy | balanced_accuracy | roc_auc | number_of_predicted_samples | number_of_rejected_samples |
| --- | --- | --- | --- | --- | --- | --- |
| 0.500 | 0.497 | 0.705 | 0.709 | 0.750 | 61.600 | 62.400 |
| 0.600 | 0.602 | 0.692 | 0.695 | 0.733 | 74.600 | 49.400 |
| 0.700 | 0.690 | 0.684 | 0.686 | 0.723 | 85.600 | 38.400 |
| 0.800 | 0.790 | 0.691 | 0.693 | 0.714 | 98.000 | 26.000 |
| 1.000 | 1.000 | 0.676 | 0.680 | 0.706 | 124.000 | 0.000 |

## 6. Group Aggregation

- Status: `ok`
- Summary path: `outputs\accuracy_boost_611\05_group_aggregation\group_aggregation_summary.csv`
- Best row: `{"source": "v10_pl1_main_baseline", "feature_set": "hand_701_v10_pl1", "unit": "group_level", "agg_method": "single_image", "threshold_policy": "default_0p5", "folds": 5, "n_mean": 124.0, "n_std": 0.0, "accuracy_mean": 0.6870967741935484, "accuracy_std": 0.0036065612540319, "balanced_accuracy_mean": 0.6913247749681446, "balanced_accuracy_std": 0.0041329097685072, "macro_f1_mean": 0.6853630507156925, "macro_f1_std": 0.0034542989656952, "auc_mean": 0.7275592192081695, "auc_std": 0.0090088754324014, "positive_rate_mean": 0.4258064516129032, "positive_rate_std": 0.0036065612540319, "mean_images_per_group_mean": 1.0, "mean_images_per_group_std": 0.0}`

## 7. Diagnostics

Key figures are saved in `outputs/accuracy_boost_611/figures/`:

- `best_model_confusion_matrix.png`
- `train_val_test_auc_bar.png`
- `high_score_distribution_train_val_test.png`
- `predicted_probability_by_true_label.png`
- `selective_prediction_coverage_accuracy.png`
- `feature_importance_top30.png` when the selected model exposes interpretable weights/importances

## 8. Recommendation

No validation-selected all-sample improvement over the formal baseline; keep these results as evidence for future optimization only.

Do not add these exploratory results to the PPT unless they pass repeated split or unseen-variety validation. They are useful for future optimization discussion and GitHub-visible reproducibility.