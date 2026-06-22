# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.739 | 0.741 | 0.739 | 0.731 | 57.4 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.746 | 0.739 | 0.738 | 79.8 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.694 | 0.699 | 0.692 | 0.676 | 124.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_logistic_l2_c0p1 | 0.747 | 0.735 | 0.708 | 0.011 | 0.048 | 0.692 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.725 | 0.711 | 0.742 | 0.014 | 0.035 | 0.738 |
| NUtE | all | median_all | select80_svm_rbf_c0p1 | 0.675 | 0.650 | 0.695 | 0.025 | 0.042 | 0.714 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_rbf_c0p1 | 0.750 | 0.754 | 0.749 | 0.750 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.746 | 0.739 | 0.738 |
| NUtE | all | median_all | select80_svm_rbf_c0p1 | 0.695 | 0.701 | 0.694 | 0.714 |
