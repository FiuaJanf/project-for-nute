# 6.11 NUtE 回归证据支撑高低筛查

## 结论

这一步不是为了证明图像可以精确预测连续 `NUtE` 数值，而是为了证明：

> NUtE 高/低分类不是单纯硬切标签或碰巧分类对，图像特征对连续 NUtE 存在真实的方向性和排序信号。

基于 6.11 修正表、V10/PL1 单图增强特征和固定 5 折 group split，连续回归的 R2 只有 `0.188`，不能说“精确预测 NUtE”。但是连续回归预测值本身按训练集中位数切成 high/low 后，仍能达到 accuracy `0.677`、AUC `0.739`。这说明即使不用二分类标签专门训练，连续预测分数也有区分高低 NUtE 的能力。

因此更合适的科研表述是：

> 图像能够捕捉与 NUtE 相关的弱到中等连续排序信号；由于精确数值回归能力有限，把任务转化为高/低潜力筛查更符合育种初筛场景。

## 数据和方法

- 表型数据：`表型数据（6.11）(1).xlsx`
- 目标指标：`NUtE`
- 图像设置：`V10 / PL1`
- 连续回归：`extra_trees`，由 validation RMSE 全局选择
- 二分类：`median_all`，训练集中位数切 high/low
- 二分类推荐模型：`select80_svm_linear_c0p1`
- 阈值规则：每个 fold 只用训练集计算 NUtE 中位数，再应用到 validation/test，避免测试集信息泄漏

复现命令：

```powershell
python scripts\analyze_regression_supports_binary_screening.py
```

输出目录：

```text
outputs/target_probe/regression_supports_binary_screening_611/
```

## 证据 1：连续回归有排序信号，但不适合吹精确测定

| Setting | Model | MAE | RMSE | R2 | Pearson | Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V10/PL1 单图 5 折测试 | `extra_trees` | `4.890` | `6.565` | `0.188` | `0.439` | `0.455` |
| unseen-variety stress test | `extra_trees` | `4.949` | `6.371` | `0.170` | `0.419` | `0.427` |

解释：

- R2 约 `0.17-0.19`，说明模型只能解释一部分连续 NUtE 变异，不能替代实验室测定。
- Pearson/Spearman 约 `0.42-0.46`，说明预测值和真实 NUtE 有稳定正相关，尤其 Spearman 支持“排序方向”存在。
- unseen-variety 检查中 `max_leakage_overlap = 0`，说明这个信号不是简单记住同一品种或同一小区。

![Regression true vs predicted](reports/figures/regression_supports_binary_screening_611/regression_true_vs_pred.png)

## 证据 2：只用连续回归预测值切 high/low，也能区分 NUtE 高低

| Method | Accuracy | Balanced Accuracy | AUC |
| --- | ---: | ---: | ---: |
| 连续回归预测值按训练集中位数切 high/low | `0.677` | `0.678` | `0.739` |
| 专门二分类模型 `select80_svm_linear_c0p1` | `0.687` | `0.691` | `0.727` |

解释：

- 回归切 high/low 的 accuracy `0.677` 与专门二分类 `0.687` 很接近。
- 回归切 high/low 的 AUC `0.739` 甚至略高于当前二分类 high-score AUC `0.727`。
- 这说明 high/low 结果不是单纯靠分类器硬切标签得到的，连续 NUtE 预测分数本身已经带有高低区分能力。

## 证据 3：模型判 high 的样本，真实 NUtE 确实更高

| Predicted class | n | True NUtE mean | True NUtE median | Q25 | Q75 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Predicted low | `310` | `33.873` | `34.023` | `30.939` | `37.297` |
| Predicted high | `310` | `39.627` | `38.585` | `35.167` | `43.536` |

模型预测为 high 的样本，真实 NUtE 平均值比预测为 low 的样本高 `5.754`，中位数高 `4.562`。这张图最适合给老师解释：模型不是只报一个 accuracy，而是它判 high 的材料在实测 NUtE 上确实整体更高。

![True NUtE by predicted class](reports/figures/regression_supports_binary_screening_611/binary_true_nute_by_predicted_class.png)

## 证据 4：分类器 high-score 越高，真实 NUtE 整体越高

| High-score bin | n | Mean high-score | Mean true NUtE | Median true NUtE | True high rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q1 | `124` | `0.300` | `34.223` | `33.657` | `0.218` |
| Q2 | `124` | `0.336` | `32.771` | `33.452` | `0.234` |
| Q3 | `124` | `0.504` | `37.143` | `36.312` | `0.395` |
| Q4 | `124` | `0.669` | `38.677` | `38.161` | `0.532` |
| Q5 | `124` | `0.709` | `40.937` | `39.724` | `0.750` |

解释要谨慎：

- 最低两个 score 桶的真实均值有波动，不能说严格单调。
- 但从中高 score 桶开始，真实 NUtE 均值和 high rate 明显上升。
- 最高 score 桶的真实 high rate 达到 `75.0%`，说明模型分数有实际筛查意义。
- 二分类 high-score 与真实连续 NUtE 的相关性为 Pearson `0.399`、Spearman `0.402`。

![Confidence bins vs true NUtE](reports/figures/regression_supports_binary_screening_611/binary_high_score_bins_true_nute.png)

## 给老师汇报时的推荐说法

不要说：

> 我们已经可以准确预测 NUtE 数值。

建议说：

> 连续回归结果显示，叶片图像与 NUtE 存在可学习的方向性关系，但精确数值预测能力有限。为了更贴合育种初筛，我们进一步把任务转化为高/低 NUtE 潜力分类。结果显示，全样本高低判断约 `68.7%`，高低两端筛查约 `74%`。更重要的是，连续回归预测值按训练集中位数切 high/low 也能达到 `67.7%` accuracy 和 `0.739` AUC，模型判 high 的样本真实 NUtE 平均值也明显更高。这说明分类结果有连续生物学信号支撑，而不是单纯阈值技巧。

## 当前边界

- 现在的结果适合解释为“高/低潜力初筛”，不适合解释为“替代实验室测定”。
- fixed group split 下，全样本 high/low 尚未稳定达到 `0.8`。
- `0.8+` 可以在更容易的 `extreme_25 + favorable random split` 中出现，但正式汇报应以 fixed group split 的 `0.687` 和低/高两端 `0.742-0.744` 为主。
- 后续若要提高上限，应优先接入师兄的机器学习分类路径，并在同一 6.11 标签和同一固定 split 下公平复现。
