# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.731 | 0.738 | 0.729 | 0.769 | 55.8 |
| NUtE | all | extreme_33 | select80_logistic_l2_c0p1 | 0.708 | 0.719 | 0.706 | 0.742 | 80.2 |
| NUtE | all | median_all | select80_logistic_l2_c0p1 | 0.662 | 0.664 | 0.659 | 0.701 | 125.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.762 | 0.733 | 0.717 | 0.030 | 0.072 | 0.750 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.731 | 0.711 | 0.688 | 0.020 | 0.044 | 0.725 |
| NUtE | all | median_all | select80_logistic_l2_c0p1 | 0.686 | 0.659 | 0.662 | 0.026 | 0.055 | 0.701 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_logistic_l2_c0p1 | 0.738 | 0.742 | 0.738 | 0.771 |
| NUtE | all | extreme_33 | extra_trees_500_leaf3 | 0.708 | 0.719 | 0.707 | 0.737 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.674 | 0.678 | 0.672 | 0.682 |
