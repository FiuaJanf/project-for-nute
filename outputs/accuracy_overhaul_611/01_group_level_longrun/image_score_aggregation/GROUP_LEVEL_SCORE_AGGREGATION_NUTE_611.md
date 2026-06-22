# Group-Level Multi-Image Score Aggregation for NUtE High/Low

This experiment trains a fixed image-level model on all available view/plant images, then aggregates image high-scores by `group_plot_rep_n`.
It tests whether multiple images make group-level NUtE screening more reliable.

## Test Summary

| Source | Feature set | Unit | Aggregation | Threshold | Images/group | Accuracy | Balanced Acc | AUC |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| v10_pl1_main_baseline | hand_701_v10_pl1 | group_level | single_image | default_0p5 | 1.0 | 0.687 | 0.691 | 0.728 |
| allviews_image_model | regular | group_level | median_score | default_0p5 | 7.9 | 0.684 | 0.687 | 0.706 |
| allviews_image_model | regular_plus_unet | group_level | vote_fraction | default_0p5 | 7.9 | 0.684 | 0.687 | 0.691 |
| allviews_image_model | regular_plus_unet | group_level | confidence_weighted_mean | default_0p5 | 7.9 | 0.684 | 0.687 | 0.684 |
| allviews_image_model | regular_plus_unet | group_level | mean_score | default_0p5 | 7.9 | 0.684 | 0.687 | 0.683 |
| allviews_image_model | regular_plus_unet | group_level | median_score | default_0p5 | 7.9 | 0.684 | 0.687 | 0.668 |
| allviews_image_model | regular_plus_unet | group_level | vote_fraction | val_calibrated | 7.9 | 0.683 | 0.687 | 0.691 |
| allviews_image_model | regular | group_level | mean_score | default_0p5 | 7.9 | 0.679 | 0.683 | 0.703 |
| allviews_image_model | regular | group_level | vote_fraction | default_0p5 | 7.9 | 0.679 | 0.684 | 0.680 |
| allviews_image_model | regular_plus_unet | group_level | confidence_weighted_mean | val_calibrated | 7.9 | 0.678 | 0.684 | 0.684 |
| allviews_image_model | regular_plus_unet | group_level | mean_score | val_calibrated | 7.9 | 0.678 | 0.684 | 0.683 |
| allviews_image_model | regular_plus_unet | group_level | max_confidence_score | default_0p5 | 7.9 | 0.676 | 0.678 | 0.697 |
| allviews_image_model | regular | group_level | vote_fraction | val_calibrated | 7.9 | 0.676 | 0.680 | 0.680 |
| v10_pl1_main_baseline | hand_701_v10_pl1 | group_level | single_image | val_calibrated | 1.0 | 0.676 | 0.680 | 0.728 |
| allviews_image_model | regular | group_level | confidence_weighted_mean | default_0p5 | 7.9 | 0.663 | 0.669 | 0.702 |
| allviews_image_model | regular_plus_unet | group_level | max_confidence_score | val_calibrated | 7.9 | 0.663 | 0.670 | 0.697 |
| allviews_image_model | regular_plus_unet | group_level | median_score | val_calibrated | 7.9 | 0.663 | 0.673 | 0.668 |
| allviews_image_model | regular | group_level | mean_score | val_calibrated | 7.9 | 0.651 | 0.659 | 0.703 |
| allviews_image_model | regular | group_level | max_confidence_score | default_0p5 | 7.9 | 0.649 | 0.656 | 0.642 |
| allviews_image_model | regular | group_level | median_score | val_calibrated | 7.9 | 0.648 | 0.663 | 0.706 |
| allviews_image_model | regular | image_level | single_image | default_0p5 | 1.0 | 0.645 | 0.651 | 0.673 |
| allviews_image_model | regular_plus_unet | image_level | single_image | default_0p5 | 1.0 | 0.644 | 0.651 | 0.674 |
| allviews_image_model | regular | group_level | confidence_weighted_mean | val_calibrated | 7.9 | 0.627 | 0.645 | 0.702 |
| allviews_image_model | regular | group_level | max_confidence_score | val_calibrated | 7.9 | 0.624 | 0.642 | 0.642 |

## Interpretation

- Best default-threshold group policy: `hand_701_v10_pl1 / single_image` with accuracy `0.687` and AUC `0.728`.
- Best policy including validation-calibrated thresholds: `hand_701_v10_pl1 / single_image / default_0p5` with accuracy `0.687` and AUC `0.728`.
- If multi-image aggregation does not beat the V10/PL1 baseline, the current demo should not claim that more images automatically improve NUtE screening.
- If it helps only with validation-calibrated thresholds, report it as diagnostic rather than the formal main result.

## Figures

- `figures/group_aggregation_accuracy_auc.png`
- `figures/group_aggregation_top_policies.png`