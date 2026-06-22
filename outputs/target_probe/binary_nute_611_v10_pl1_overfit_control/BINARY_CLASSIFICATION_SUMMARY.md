# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.744 | 0.748 | 0.744 | 0.761 | 57.0 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.746 | 0.739 | 0.760 | 79.8 |
| NUtE | all | median_all | select200_svm_rbf | 0.681 | 0.686 | 0.679 | 0.733 | 124.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_rbf_c0p1 | 0.747 | 0.734 | 0.744 | 0.013 | 0.053 | 0.780 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.719 | 0.716 | 0.742 | 0.004 | 0.047 | 0.749 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.672 | 0.653 | 0.687 | 0.018 | 0.066 | 0.728 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select200_svm_rbf | 0.748 | 0.751 | 0.747 | 0.809 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.746 | 0.739 | 0.760 |
| NUtE | all | median_all | select120_svm_linear_c0p1 | 0.687 | 0.691 | 0.685 | 0.717 |
