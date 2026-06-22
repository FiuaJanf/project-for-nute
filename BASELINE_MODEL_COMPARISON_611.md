# NUtE High/Low Baseline Model Comparison (6.11 Corrected)

## 可以直接回复组员的话

有跑出来的 test 结果，不是口头说的。
我们在 corrected 6.11 数据、V10/PL1 图像、hand_701 图像特征和无泄漏 group split 下，比较过 SVM、Logistic/Ridge、RandomForest、ExtraTrees、HistGradientBoosting、XGBoost、LightGBM、CatBoost 等传统机器学习基线。

正式 high/low 模型是 `select80_svm_linear_c0p1`，test accuracy 为 `0.687`，test AUC 为 `0.728`，train-val AUC gap 为 `0.066`，leakage count 为 `0`。
SVM RBF 的 test AUC 更高一些，但 train-val gap 也更大；RandomForest、ExtraTrees 和 boosting 类模型没有稳定超过正式模型。因此 PPT 里可以放一页“多模型基线比较”，说明最终选择 Linear SVM 是因为它在 accuracy、稳定性和过拟合控制之间更稳。

## PPT 可用对比表

所有结果均为 6.11 corrected 口径；特征源为 `v10_pl1_hand701`；`Leakage` 为泄漏 group 数。

| Method | Model row | Val Acc | Test Acc | Test AUC | Train-Val AUC Gap | Leakage | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| SVM Linear | `baseline_select80_svm_linear_c0p1` | 0.654 | **0.687** | 0.728 | **0.066** | 0 | 正式 high/low 筛查模型，稳定性最好 |
| SVM RBF | `svm_rbf_k80_c0p3` | 0.652 | **0.687** | **0.746** | 0.087 | 0 | AUC 更高，但 gap 更大 |
| Logistic Regression | `logistic_l2_k80_c0p1` | 0.640 | 0.671 | 0.721 | 0.078 | 0 | 线性基线，略低于正式模型 |
| Ridge | `ridge_k80_alpha1` | 0.633 | 0.647 | 0.706 | 0.099 | 0 | 简单线性基线，表现较弱 |
| RandomForest | `random_forest_700_sqrt_leaf5` | 0.650 | 0.655 | 0.722 | 0.319 | 0 | 非线性树模型，但过拟合 gap 较大 |
| ExtraTrees | `extra_trees_600_sqrt_leaf3` | 0.654 | 0.676 | 0.733 | 0.322 | 0 | 接近正式模型，但 gap 明显更大 |
| HistGradientBoosting | `hist_gbdt_lr020_leaf7_l2p5` | 0.645 | 0.647 | 0.691 | 0.305 | 0 | boosting 对照，未超过正式模型 |
| XGBoost | `xgboost_lr020_depth2` | 0.644 | 0.660 | 0.704 | 0.214 | 0 | boosting 对照，未超过正式模型 |
| LightGBM | `lightgbm_lr015_leaves7_leaf20` | 0.640 | 0.645 | 0.703 | 0.287 | 0 | boosting 对照，未超过正式模型 |
| CatBoost | `catboost_depth4_lr020` | 0.648 | 0.661 | 0.715 | 0.223 | 0 | boosting 对照，未超过正式模型 |

## PPT 建议标题

**多模型基线比较支持 Linear SVM 作为稳健筛查模型**

## PPT 建议讲法

> 为了避免只展示单一模型，我们在相同 corrected 6.11 数据、相同 V10/PL1 图像特征和相同无泄漏 group split 下，比较了多种传统机器学习基线。结果显示，SVM、Logistic、RandomForest、ExtraTrees 和 boosting 模型均能学到一定 NUtE high/low 信号；其中 Linear SVM 的 test accuracy 达到 0.687，且 train-val AUC gap 较小，因此作为正式筛查模型。RBF SVM 的 AUC 略高，但过拟合 gap 更大，所以不作为主结果。

## 原始结果文件

- `outputs/target_probe/binary_nute_611_v10_pl1_overfit_control/model_summary.csv`
- `outputs/accuracy_boost_611/01_model_search/model_search_summary.csv`
- `outputs/accuracy_boost_longrun_611/02_long_model_search/model_search_summary.csv`
- `LONGRUN_ACCURACY_BOOST_SUMMARY.md`
- `ACCURACY_BOOST_SUMMARY.md`

## 需要注意的口径

- 不要说“我们的模型全面超过所有模型”。SVM RBF 的 AUC 确实更高。
- 更准确的说法是：正式模型在 accuracy 相同的情况下，过拟合 gap 更小，更适合作为稳健 high/low 筛查模型。
- test 结果可以展示，但模型选择逻辑要强调 validation-selected 和 overfit-control。
- 这张表用于证明“我们做过基线模型比较”，不是用来夸大模型已经能精确测量 NUtE。
