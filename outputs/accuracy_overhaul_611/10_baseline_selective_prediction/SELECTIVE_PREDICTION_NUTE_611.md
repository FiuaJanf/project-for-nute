# NUtE Selective Prediction / High-Confidence Screening (6.11 corrected)

This analysis keeps the overfit-controlled `median_all` model fixed and changes only the decision policy.
For each fold, the confidence cutoff is chosen on the validation split and then applied to the test split.

## Main Result

| Target coverage | Actual coverage | Selected N | Accuracy | Balanced Acc | AUC | Pred-high precision | Pred-low precision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 23.1% | 143 | 0.755 | 0.746 | 0.731 | 0.759 | 0.750 |
| 30% | 34.2% | 212 | 0.745 | 0.740 | 0.747 | 0.742 | 0.750 |
| 40% | 44.2% | 274 | 0.759 | 0.760 | 0.761 | 0.728 | 0.795 |
| 50% | 51.8% | 321 | 0.757 | 0.761 | 0.763 | 0.705 | 0.813 |
| 60% | 62.7% | 389 | 0.740 | 0.745 | 0.761 | 0.673 | 0.808 |
| 70% | 73.9% | 458 | 0.705 | 0.711 | 0.751 | 0.632 | 0.781 |
| 80% | 82.3% | 510 | 0.700 | 0.706 | 0.744 | 0.625 | 0.779 |
| 100% | 100.0% | 620 | 0.687 | 0.691 | 0.727 | 0.613 | 0.761 |

## Interpretation

- Full-test accuracy from the same fixed model is `0.687`.
- Selective prediction is useful only if high-confidence subsets improve reliability enough to justify leaving uncertain samples uncalled.
- This is aligned with a breeding-screening workflow: prioritize confident high/low candidates for follow-up measurement.

## Figures

- `figures/selective_accuracy_vs_coverage.png`
- `figures/selective_precision_vs_coverage.png`