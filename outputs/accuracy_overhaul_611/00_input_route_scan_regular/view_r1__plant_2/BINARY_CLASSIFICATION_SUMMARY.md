# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.726 | 0.729 | 0.726 | 0.714 | 54.8 |
| NUtE | all | extreme_33 | extra_trees_500_leaf3 | 0.703 | 0.702 | 0.697 | 0.722 | 78.0 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.675 | 0.677 | 0.672 | 0.651 | 123.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_rbf_c0p1 | 0.743 | 0.719 | 0.719 | 0.023 | 0.029 | 0.743 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.725 | 0.708 | 0.715 | 0.017 | 0.044 | 0.698 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.667 | 0.653 | 0.675 | 0.014 | 0.033 | 0.651 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.726 | 0.729 | 0.726 | 0.714 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.741 | 0.742 | 0.737 | 0.744 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.675 | 0.677 | 0.672 | 0.651 |
