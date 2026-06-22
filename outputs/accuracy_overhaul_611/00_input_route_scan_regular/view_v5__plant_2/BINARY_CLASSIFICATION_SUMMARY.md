# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.738 | 0.741 | 0.738 | 0.728 | 55.0 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.749 | 0.751 | 0.746 | 0.747 | 79.0 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.684 | 0.684 | 0.681 | 0.698 | 124.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.757 | 0.739 | 0.738 | 0.018 | 0.063 | 0.728 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.727 | 0.716 | 0.749 | 0.011 | 0.037 | 0.747 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.672 | 0.644 | 0.684 | 0.028 | 0.029 | 0.698 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.738 | 0.741 | 0.738 | 0.728 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.749 | 0.751 | 0.746 | 0.747 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.684 | 0.684 | 0.681 | 0.698 |
