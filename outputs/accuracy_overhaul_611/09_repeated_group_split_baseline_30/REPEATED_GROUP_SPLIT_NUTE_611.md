# Repeated Group Split Stability Check for NUtE High/Low Screening

This experiment keeps the model fixed (`select80_svm_linear_c0p1`) and repeats leakage-free group splits.
It is not a model search. It checks whether the NUtE high/low signal is stable when the group split changes.

- Repeats: `30`
- Split: repeated 75/15/10 train/validation/test group split
- Total leaking group count across repeats: `0`

## Test Metric Summary

| Metric | Mean | Std | Median | Q10 | Q90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| accuracy | 0.676 | 0.029 | 0.680 | 0.639 | 0.704 |
| balanced_accuracy | 0.676 | 0.029 | 0.680 | 0.640 | 0.704 |
| macro_f1 | 0.676 | 0.029 | 0.680 | 0.638 | 0.704 |
| auc | 0.689 | 0.035 | 0.692 | 0.650 | 0.735 |
| score_true_pearson | 0.410 | 0.044 | 0.410 | 0.366 | 0.469 |
| score_true_spearman | 0.390 | 0.046 | 0.390 | 0.335 | 0.447 |

## Interpretation

- If the mean accuracy/AUC remains above random under repeated group splits, the project can say the signal is not only a lucky single split.
- If the standard deviation is large, the report should emphasize signal instability and keep the conclusion as screening-level evidence.
- This supports the current cautious storyline: image phenotypes carry NUtE-related signal, but the signal is not strong enough for precise measurement.

## Figures

- `figures/repeated_group_split_metric_distribution.png`
- `figures/repeated_group_split_auc_gap.png`