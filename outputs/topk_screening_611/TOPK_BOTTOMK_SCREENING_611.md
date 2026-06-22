# Top-K / Bottom-K NUtE Screening Analysis (6.11 corrected)

This analysis uses the overfit-controlled `select80_svm_linear_c0p1` high/low model and only the test split predictions.
It is intended to support the screening interpretation, not to replace the formal fixed group split metrics.

## Key Takeaways

- Top 20% predicted-high samples have true high rate `0.750` and mean true NUtE `40.937`.
- Bottom 20% predicted-low samples have true low rate `0.782` and mean true NUtE `34.223`.
- The mean true NUtE difference between Top 20% and Bottom 20% is `6.713`.
- Interpretation: the model is more useful for prioritizing high/low-end materials than for assigning every middle sample with high certainty.

## Summary Table

| strategy | direction | coverage | selected_n | true_high_rate | true_low_rate | mean_true_nute | mean_nute_minus_overall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Top 10% | predicted_high | 0.100 | 62 | 0.742 | 0.258 | 40.976 | 4.226 |
| Bottom 10% | predicted_low | 0.100 | 62 | 0.242 | 0.758 | 34.733 | -2.017 |
| Top 20% | predicted_high | 0.200 | 124 | 0.750 | 0.250 | 40.937 | 4.186 |
| Bottom 20% | predicted_low | 0.200 | 124 | 0.218 | 0.782 | 34.223 | -2.527 |
| Top 30% | predicted_high | 0.300 | 186 | 0.677 | 0.323 | 40.216 | 3.466 |
| Bottom 30% | predicted_low | 0.300 | 186 | 0.199 | 0.801 | 33.696 | -3.054 |

## Reporting Sentence

When only the most confidently ranked samples are used for screening, the two ends show clearer NUtE separation; middle samples should be treated as uncertain and kept for follow-up laboratory measurement.
