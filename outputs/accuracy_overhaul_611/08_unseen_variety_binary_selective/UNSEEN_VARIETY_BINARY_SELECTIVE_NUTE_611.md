# Unseen-Variety NUtE High/Low Screening and Selective Prediction

This companion analysis evaluates the high/low screening task when test varieties are completely absent from training.
It uses the same repeated variety-held-out split design as the continuous unseen-variety check.

- Model: `select80_svm_linear_c0p1`
- Repeats: `10`
- Varieties: `200`
- Total variety/group leakage overlap: `0`

## Full-Coverage Test Summary

| Accuracy | Balanced Acc | Macro-F1 | AUC | Pearson(score, NUtE) | Spearman(score, NUtE) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.674 +/- 0.024 | 0.675 +/- 0.024 | 0.674 +/- 0.024 | 0.697 +/- 0.031 | 0.408 | 0.396 |

## Selective Prediction Summary

| Target coverage | Actual coverage | Acc mean | Acc std | AUC mean | Pred-high precision | Pred-low precision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 19.2% | 0.711 | 0.073 | 0.711 | 0.730 | 0.701 |
| 30% | 27.5% | 0.712 | 0.049 | 0.710 | 0.715 | 0.714 |
| 40% | 36.7% | 0.705 | 0.040 | 0.709 | 0.706 | 0.705 |
| 50% | 46.2% | 0.702 | 0.043 | 0.707 | 0.698 | 0.709 |
| 60% | 56.8% | 0.699 | 0.036 | 0.707 | 0.691 | 0.708 |
| 70% | 68.5% | 0.697 | 0.033 | 0.706 | 0.692 | 0.705 |
| 80% | 78.8% | 0.692 | 0.025 | 0.704 | 0.679 | 0.705 |
| 100% | 100.0% | 0.674 | 0.024 | 0.697 | 0.677 | 0.671 |

## Interpretation

- Full unseen-variety high/low accuracy is `0.674` on average.
- Best mean selective accuracy is `0.712` at `27.5%` mean coverage.
- This is stricter than the fixed group split. If the result is lower, it should be reported as the boundary of current generalization.
- The formal conclusion should remain screening-level: transferable signal exists, but new-variety deployment still needs more data and validation.

## Figures

- `figures/unseen_variety_selective_accuracy_by_coverage.png`
- `figures/unseen_variety_binary_accuracy_distribution.png`