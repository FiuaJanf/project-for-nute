# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.708 | 0.710 | 0.708 | 0.780 | 56.8 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.709 | 0.710 | 0.706 | 0.744 | 81.2 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.690 | 0.694 | 0.689 | 0.711 | 126.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_rbf_c0p1 | 0.735 | 0.729 | 0.719 | 0.006 | 0.030 | 0.791 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.714 | 0.714 | 0.709 | -0.000 | 0.030 | 0.744 |
| NUtE | all | median_all | select80_svm_rbf_c0p1 | 0.666 | 0.650 | 0.649 | 0.015 | 0.041 | 0.677 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_logistic_l2_c0p1 | 0.743 | 0.745 | 0.743 | 0.797 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.746 | 0.751 | 0.744 | 0.781 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.690 | 0.694 | 0.689 | 0.711 |
