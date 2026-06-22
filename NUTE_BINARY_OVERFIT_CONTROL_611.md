# NUtE Binary Overfit Control

This note records the anti-overfitting rerun for corrected 6.11 NUtE binary classification.

## What Changed

- Added lower-complexity SVM candidates: smaller `SelectKBest` feature counts and smaller `C`.
- Added linear SVM and more regularized tree/gradient-boosting candidates.
- Added `train_val_accuracy_gap`, `train_val_auc_gap`, and `overfit_penalized_score` to model selection summaries.
- Selected robust models with a penalty for train-validation gaps, instead of only chasing validation accuracy.

## Before vs After

| Mode | Previous Model | Previous Test Acc | Previous AUC Gap | Overfit-Controlled Model | New Test Acc | New AUC Gap | Test Acc Change | AUC Gap Change |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| median_all | `select200_svm_rbf` | 0.681 | 0.161 | `select80_svm_linear_c0p1` | 0.687 | 0.066 | +0.006 | -0.095 |
| extreme_33 | `select200_svm_rbf` | 0.734 | 0.142 | `select80_svm_rbf_c0p1` | 0.742 | 0.047 | +0.008 | -0.094 |
| extreme_25 | `select200_svm_rbf` | 0.748 | 0.169 | `select80_svm_rbf_c0p1` | 0.744 | 0.053 | -0.004 | -0.116 |

## Recommended Models

| Mode | Recommended Model | Reason |
| --- | --- | --- |
| `median_all` | `select80_svm_linear_c0p1` | Slightly better test accuracy than the old RBF model, with much smaller AUC gap. |
| `extreme_33` | `select80_svm_rbf_c0p1` | Test accuracy improves and overfitting gap drops sharply. |
| `extreme_25` | `select80_svm_rbf_c0p1` | Test accuracy is almost unchanged, while AUC gap is far lower. |

## Interpretation

The anti-overfitting run improves model stability. The biggest change is not headline accuracy, but the reduction in train-validation AUC gap. This makes the binary NUtE result easier to defend scientifically.

Use this wording in reports:

> After regularizing the binary NUtE classifiers, the train-validation AUC gap dropped substantially while test accuracy stayed similar or slightly improved. The fixed-split high/low NUtE result is therefore better interpreted as a stable screening signal, not a memorized training-set artifact.

## Figures

- `outputs/target_probe/binary_nute_611_v10_pl1_overfit_control/figures/nute_overfit_control_comparison.png`
- `outputs/target_probe/binary_nute_611_v10_pl1_overfit_control/figures/nute_overfit_control_train_val_test.png`
