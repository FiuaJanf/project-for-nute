# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.748 | 0.750 | 0.748 | 0.746 | 55.4 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.743 | 0.738 | 0.734 | 79.2 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.687 | 0.689 | 0.685 | 0.681 | 124.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.755 | 0.729 | 0.748 | 0.025 | 0.078 | 0.746 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.729 | 0.712 | 0.742 | 0.016 | 0.057 | 0.734 |
| NUtE | all | median_all | select80_svm_rbf_c0p1 | 0.663 | 0.649 | 0.684 | 0.014 | 0.024 | 0.699 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | extra_trees_500_leaf3 | 0.777 | 0.778 | 0.776 | 0.803 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.765 | 0.761 | 0.759 | 0.743 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.687 | 0.689 | 0.685 | 0.681 |
