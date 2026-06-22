# 6.11 Corrected NUtE / TotalN Binary Classification Check

## Question

师兄说 `NUtE` 高/低二分类 accuracy 可以到 `0.8`。本次检查的目的不是直接否定或确认这个数，而是先对齐口径：

- 标签使用 `表型数据（6.11）(1).xlsx`
- 目标主要看 `NUtE`，同时补看 `TotalN`
- 分类只分高/低两类
- 分别测试所有样本高/低，以及只保留高低两端的更容易任务

Update after overfit-control rerun:

- The initial `select200_svm_rbf` model is useful as the first strong baseline, but it had a larger train-validation AUC gap.
- The recommended corrected NUtE binary models are now documented in `NUTE_BINARY_OVERFIT_CONTROL_611.md`.
- Recommended fixed-split NUtE results after regularization:
  - median split: `select80_svm_linear_c0p1`, accuracy `0.687`
  - low/high thirds: `select80_svm_rbf_c0p1`, accuracy `0.742`
  - low/high quartiles: `select80_svm_rbf_c0p1`, accuracy `0.744`

## Label Definitions

所有阈值都只用每折训练集计算，再应用到 validation/test。

| Mode | Definition | Interpretation |
| --- | --- | --- |
| `median_all` | 所有样本按 train median 分 low/high | 最严格，所有样本都要判断 |
| `extreme_33` | 只保留 train 低 1/3 和高 1/3，中间 1/3 丢掉 | 高低两端筛查 |
| `extreme_25` | 只保留 train 最低 25% 和最高 25%，中间 50% 丢掉 | 最容易，最接近“只看明显高低” |

## Main Results

### Single-Image V10/PL1, Corrected NUtE

Command output:

```text
outputs/target_probe/binary_nute_611_v10_pl1_all_models/
```

| Target | Cohort | Mode | Selected Model | Test Accuracy | Balanced Accuracy | Macro-F1 | AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | `median_all` | `select200_svm_rbf` | 0.681 | 0.686 | 0.679 | 0.733 |
| NUtE | all | `extreme_33` | `select200_svm_rbf` | 0.734 | 0.740 | 0.732 | 0.769 |
| NUtE | all | `extreme_25` | `select200_svm_rbf` | 0.748 | 0.751 | 0.747 | 0.809 |

Interpretation:

- 二分类确实明显高于三分类和连续回归。
- 只看最低/最高 25% 时，AUC 已经到 `0.809`，说明模型对高低两端有一定排序能力。
- 但在当前 fixed group split 上，正式 validation-selected accuracy 还没有到 `0.8`。

### Single-Image V10/PL1, Corrected TotalN

Command output:

```text
outputs/target_probe/binary_totaln_611_v10_pl1_all_models/
```

| Target | Cohort | Mode | Selected Model | Test Accuracy | Balanced Accuracy | Macro-F1 | AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| TotalN | all | `median_all` | `select200_svm_rbf` | 0.685 | 0.686 | 0.678 | 0.771 |
| TotalN | all | `extreme_33` | `select200_svm_rbf` | 0.727 | 0.712 | 0.711 | 0.796 |
| TotalN | all | `extreme_25` | `select200_svm_rbf` | 0.713 | 0.711 | 0.703 | 0.782 |

TotalN 高低分类和 NUtE 大致同一水平，没有稳定超过 NUtE。

### Replicate Check For NUtE

Command output:

```text
outputs/target_probe/binary_nute_611_v10_pl1_reps/
```

| Cohort | median_all | extreme_33 | extreme_25 |
| --- | ---: | ---: | ---: |
| all | 0.681 | 0.734 | 0.748 |
| rep1 only | 0.494 | 0.509 | 0.433 |
| rep2 only | 0.571 | 0.630 | 0.581 |

单独看 `rep1` 或 `rep2` 都没有更好。当前可学习信号主要来自合并后的总体分布，不是某一个重复单独特别强。

### Group-Level Multi-Image Features, Corrected NUtE

Command output:

```text
outputs/target_probe/group_binary_nute_611_unet_all/
```

| Target | Cohort | Mode | Selected Model | Test Accuracy | Balanced Accuracy | Macro-F1 | AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| NUtE | all | `median_all` | `select400_svm_rbf` | 0.662 | 0.667 | 0.660 | 0.705 |
| NUtE | all | `extreme_33` | `extra_trees_700` | 0.713 | 0.722 | 0.711 | 0.773 |
| NUtE | all | `extreme_25` | `extra_trees_700` | 0.724 | 0.729 | 0.723 | 0.795 |

当前组级多图特征没有超过单图 V10/PL1 的二分类结果。

## Random Split Diagnostic

Command output:

```text
outputs/target_probe/binary_nute_611_v10_pl1_random_diagnostic/
```

This is diagnostic only. It should not replace the fixed group split result.

| Mode | Mean Accuracy | Max Accuracy Across 50 Random Splits | Min Accuracy |
| --- | ---: | ---: | ---: |
| `median_all` | 0.664 | 0.776 | 0.592 |
| `extreme_33` | 0.708 | 0.780 | 0.598 |
| `extreme_25` | 0.730 | 0.817 | 0.613 |

This explains how an `accuracy ~= 0.8` result can appear: under the easiest high-vs-low definition (`extreme_25`) and a favorable random split, one run reached `0.817`. The stable mean was still about `0.730`.

## Current Conclusion

在我们的 corrected 6.11 标签、V10/PL1 特征和固定 group split 下：

> `NUtE` 高/低二分类能稳定做到约 `0.68`（全样本 median high/low），只看高低两端可到约 `0.73-0.75`。随机划分中最容易口径偶尔能到 `0.8+`，但正式汇报不能直接说稳定达到 `0.8`。

和师兄对齐时要问清楚：

1. `0.8` 是全样本按中位数高/低，还是去掉中间样本后只分明显高低？
2. 是随机图片划分、随机小区划分，还是固定 group split？
3. 是否每折阈值只用训练集计算？
4. 是否用了同一植株/同一小区多张图片导致训练测试信息重叠？
5. accuracy 是单次最高结果、平均结果，还是 validation-selected test 结果？

如果师兄的 `0.8` 是 `extreme_25 + random split`，那我们已经能解释并部分复现；如果师兄是在严格 fixed group split、全样本 high/low 上稳定 `0.8`，那他的方法确实明显强于我们当前路线，值得接入到本项目同一套 split 中公平复现。

## Reproduction Commands

```powershell
python -B scripts\evaluate_binary_efficiency_classification.py --targets NUtE --cohorts all,rep1,rep2 --modes median_all,extreme_33,extreme_25 --output-dir outputs\target_probe\binary_nute_611_v10_pl1_reps --models extra_trees_500,hist_gbdt,select200_svm_rbf,svm_rbf,logistic_l2

python -B scripts\evaluate_binary_efficiency_classification.py --targets NUtE --cohorts all --modes median_all,extreme_33,extreme_25 --output-dir outputs\target_probe\binary_nute_611_v10_pl1_all_models --models extra_trees_500,extra_trees_1000,random_forest_500,hist_gbdt,select200_svm_rbf,svm_rbf,logistic_l2,select120_logistic_l2

python -B scripts\evaluate_binary_efficiency_classification.py --targets TotalN --cohorts all --modes median_all,extreme_33,extreme_25 --output-dir outputs\target_probe\binary_totaln_611_v10_pl1_all_models --models extra_trees_500,extra_trees_1000,random_forest_500,hist_gbdt,select200_svm_rbf,svm_rbf,logistic_l2,select120_logistic_l2

python -B scripts\evaluate_group_binary_efficiency_classification.py --targets NUtE --cohorts all --modes median_all,extreme_33,extreme_25 --output-dir outputs\target_probe\group_binary_nute_611_unet_all --models select400_svm_rbf,select200_svm_rbf,select400_logistic_l2,extra_trees_700,hist_gbdt
```
