# Long-run NUtE Accuracy Boost Experiments (6.11 corrected)

Status: exploratory. This does not replace the formal PPT/demo results.

## Baseline

- Formal high/low baseline accuracy: `0.687`
- Formal high/low baseline AUC: `0.727`
- Rechecked baseline accuracy: `0.687`
- Rechecked baseline AUC: `0.727`
- Leakage count: `0`

## 1. Group-level / multi-image aggregation

| model | feature_source | val_roc_auc | test_accuracy | test_roc_auc | train_val_auc_gap | leaking_group_count |
| --- | --- | --- | --- | --- | --- | --- |
| extra_trees_600_sqrt_leaf3 | allviews_regular_median | 0.703 | 0.690 | 0.727 | 0.297 | 0 |
| extra_trees_600_sqrt_leaf3 | allviews_regular_mean | 0.702 | 0.657 | 0.731 | 0.298 | 0 |
| extra_trees_600_sqrt_leaf3 | allviews_regular_mean_std | 0.701 | 0.679 | 0.732 | 0.299 | 0 |
| extra_trees_600_sqrt_leaf3 | allviews_regular_plus_unet_mean | 0.698 | 0.660 | 0.740 | 0.302 | 0 |
| lightgbm_lr015_leaves7_leaf20 | allviews_regular_median | 0.698 | 0.676 | 0.701 | 0.274 | 0 |
| lightgbm_lr015_leaves7_leaf20 | allviews_regular_plus_unet_mean | 0.696 | 0.648 | 0.713 | 0.280 | 0 |
| baseline_select80_svm_linear_c0p1 | allviews_regular_mean | 0.692 | 0.684 | 0.706 | 0.060 | 0 |
| baseline_select80_svm_linear_c0p1 | allviews_regular_mean_std | 0.692 | 0.684 | 0.707 | 0.060 | 0 |

Image-score aggregation result:

- Status: `ok`
- Summary path: `outputs\accuracy_boost_longrun_611\01_group_level_longrun\image_score_aggregation\group_aggregation_summary.csv`
- Best row: `{"source": "v10_pl1_main_baseline", "feature_set": "hand_701_v10_pl1", "unit": "group_level", "agg_method": "single_image", "threshold_policy": "default_0p5", "folds": 5, "n_mean": 124.0, "n_std": 0.0, "accuracy_mean": 0.6870967741935484, "accuracy_std": 0.0036065612540319, "balanced_accuracy_mean": 0.6913247749681446, "balanced_accuracy_std": 0.0041329097685072, "macro_f1_mean": 0.6853630507156925, "macro_f1_std": 0.0034542989656952, "auc_mean": 0.7275592192081695, "auc_std": 0.0090088754324014, "positive_rate_mean": 0.4258064516129032, "positive_rate_std": 0.0036065612540319, "mean_images_per_group_mean": 1.0, "mean_images_per_group_std": 0.0}`

## 2. Long model search

| model | val_roc_auc | val_accuracy | test_accuracy | test_roc_auc | train_val_auc_gap | leaking_group_count |
| --- | --- | --- | --- | --- | --- | --- |
| random_forest_700_sqrt_leaf5 | 0.681 | 0.650 | 0.655 | 0.722 | 0.319 | 0 |
| catboost_depth4_lr020 | 0.679 | 0.648 | 0.661 | 0.715 | 0.223 | 0 |
| extra_trees_600_sqrt_leaf3 | 0.678 | 0.654 | 0.676 | 0.733 | 0.322 | 0 |
| xgboost_lr020_depth2 | 0.678 | 0.644 | 0.660 | 0.704 | 0.214 | 0 |
| xgboost_lr030_depth3 | 0.678 | 0.645 | 0.639 | 0.694 | 0.310 | 0 |
| catboost_depth3_lr025 | 0.676 | 0.639 | 0.655 | 0.706 | 0.194 | 0 |
| lightgbm_lr025_leaves15_leaf15 | 0.676 | 0.634 | 0.637 | 0.698 | 0.324 | 0 |
| lightgbm_lr015_leaves7_leaf20 | 0.675 | 0.640 | 0.645 | 0.703 | 0.287 | 0 |
| extra_trees_900_mf040_leaf5 | 0.674 | 0.646 | 0.665 | 0.713 | 0.326 | 0 |
| extra_trees_900_mf025_leaf2 | 0.673 | 0.643 | 0.658 | 0.711 | 0.327 | 0 |
| hist_gbdt_lr030_leaf15_l2p1 | 0.667 | 0.633 | 0.639 | 0.685 | 0.333 | 0 |
| hist_gbdt_lr020_leaf7_l2p5 | 0.666 | 0.645 | 0.647 | 0.691 | 0.305 | 0 |

## 3. Ensemble / regression-fusion

| model | val_roc_auc | val_accuracy | test_accuracy | test_roc_auc | train_val_auc_gap | leaking_group_count |
| --- | --- | --- | --- | --- | --- | --- |
| regression_classification_fusion | 0.675 | 0.646 | 0.666 | 0.714 | 0.283 | 0 |
| top5_val_auc_mean | 0.672 | 0.632 | 0.647 | 0.716 | 0.132 | 0 |
| top3_val_auc_mean | 0.671 | 0.634 | 0.644 | 0.716 | 0.140 | 0 |
| top8_val_auc_mean | 0.670 | 0.634 | 0.648 | 0.721 | 0.119 | 0 |

## 4. Stable feature selection

| model | selected_feature_set | val_roc_auc | test_accuracy | test_roc_auc | train_val_auc_gap |
| --- | --- | --- | --- | --- | --- |
| ridge_k80_alpha1 | stable_top50 | 0.667 | 0.650 | 0.714 | 0.077 |
| ridge_k80_alpha1 | stable_top100 | 0.663 | 0.648 | 0.709 | 0.096 |
| ridge_k80_alpha1 | stable_top200 | 0.660 | 0.647 | 0.706 | 0.099 |
| ridge_k80_alpha1 | stable_top300 | 0.660 | 0.647 | 0.706 | 0.099 |
| logistic_l2_k100_c0p2 | stable_top100 | 0.657 | 0.663 | 0.723 | 0.087 |
| baseline_select80_svm_linear_c0p1 | stable_top100 | 0.657 | 0.687 | 0.729 | 0.062 |
| baseline_select80_svm_linear_c0p1 | stable_top200 | 0.656 | 0.687 | 0.728 | 0.066 |
| baseline_select80_svm_linear_c0p1 | stable_top300 | 0.656 | 0.687 | 0.728 | 0.066 |

## 5. Selective prediction

| source | target_coverage | coverage_mean | accuracy_mean | accuracy_std | roc_auc_mean | retained_n_mean |
| --- | --- | --- | --- | --- | --- | --- |
| best_ensemble::regression_classification_fusion | 1.000 | 1.000 | 0.666 | 0.018 | 0.714 | 124.000 |
| best_ensemble::regression_classification_fusion | 0.900 | 0.903 | 0.675 | 0.021 | 0.720 | 112.000 |
| best_ensemble::regression_classification_fusion | 0.800 | 0.798 | 0.685 | 0.018 | 0.729 | 99.000 |
| best_ensemble::regression_classification_fusion | 0.700 | 0.702 | 0.699 | 0.021 | 0.739 | 87.000 |
| best_ensemble::regression_classification_fusion | 0.600 | 0.597 | 0.716 | 0.021 | 0.751 | 74.000 |
| best_ensemble::regression_classification_fusion | 0.500 | 0.500 | 0.742 | 0.032 | 0.762 | 62.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 1.000 | 1.000 | 0.655 | 0.017 | 0.722 | 124.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.900 | 0.903 | 0.679 | 0.006 | 0.731 | 112.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.800 | 0.798 | 0.693 | 0.012 | 0.741 | 99.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.700 | 0.702 | 0.724 | 0.014 | 0.750 | 87.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.600 | 0.597 | 0.741 | 0.018 | 0.757 | 74.000 |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.500 | 0.500 | 0.745 | 0.027 | 0.763 | 62.000 |

## 6. Repeated group split validation

| model | accuracy_mean | accuracy_std | roc_auc_mean | roc_auc_std | train_val_auc_gap_mean | leaking_group_count_max |
| --- | --- | --- | --- | --- | --- | --- |
| best_model_search::random_forest_700_sqrt_leaf5 | 0.655 | 0.033 | 0.684 | 0.038 | 0.309 | 0 |
| stable_simple_logistic | 0.647 | 0.026 | 0.674 | 0.033 | 0.074 | 0 |
| formal_baseline_like | 0.669 | 0.026 | 0.669 | 0.038 | 0.060 | 0 |

## Direct answers

1. Stable full-sample improvement over baseline? `False`
2. Best fixed-split candidate accuracy observed here: `0.690`
3. Best fixed-split candidate AUC observed here: `0.727`
4. Any selective-prediction gain should be reported with coverage; it is not the same as full-sample accuracy.
5. Any large train-val AUC gap should be treated as overfitting risk, even when test accuracy looks attractive.

## Recommendation

No candidate shows a stable validation-selected improvement strong enough to replace the formal 6.11 result. Keep these outputs as optimization evidence and future-work material.

Generated files live under `outputs/accuracy_boost_longrun_611/`.