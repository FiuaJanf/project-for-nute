# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.748 | 0.749 | 0.748 | 0.726 | 53.2 |
| NUtE | all | extreme_33 | hist_gbdt_regularized | 0.700 | 0.706 | 0.698 | 0.753 | 76.6 |
| NUtE | all | median_all | select80_logistic_l2_c0p1 | 0.678 | 0.683 | 0.676 | 0.654 | 121.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.752 | 0.734 | 0.748 | 0.017 | 0.072 | 0.726 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.728 | 0.720 | 0.752 | 0.008 | 0.058 | 0.718 |
| NUtE | all | median_all | select80_logistic_l2_c0p1 | 0.673 | 0.656 | 0.678 | 0.017 | 0.056 | 0.654 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.748 | 0.749 | 0.748 | 0.726 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.752 | 0.752 | 0.748 | 0.718 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.691 | 0.693 | 0.689 | 0.635 |
