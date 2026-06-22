# Corrected 6.11 Binary Efficiency Classification

Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.

| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.744 | 0.748 | 0.744 | 0.709 | 57.0 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.742 | 0.746 | 0.739 | 0.740 | 79.8 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.687 | 0.691 | 0.685 | 0.710 | 124.0 |

## Overfit-Penalized Selection

This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.

| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_linear_c0p1 | 0.747 | 0.734 | 0.744 | 0.013 | 0.023 | 0.709 |
| NUtE | all | extreme_33 | select80_svm_linear_c0p1 | 0.721 | 0.716 | 0.742 | 0.005 | 0.022 | 0.740 |
| NUtE | all | median_all | select80_svm_linear_c0p1 | 0.671 | 0.654 | 0.687 | 0.016 | 0.036 | 0.710 |

## Best Exploratory Test Accuracy By Setting

This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.

| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | extreme_25 | select80_svm_rbf_c0p1 | 0.758 | 0.761 | 0.758 | 0.752 |
| NUtE | all | extreme_33 | select80_svm_rbf_c0p1 | 0.754 | 0.757 | 0.751 | 0.732 |
| NUtE | all | median_all | extra_trees_500_leaf3 | 0.690 | 0.693 | 0.688 | 0.704 |
