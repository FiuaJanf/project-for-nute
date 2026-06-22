# 6.11 NUtE Pretrained Image Embedding Probe

## 目的

本次只做一个小规模 probe，回答一个很具体的问题：

> 预训练深度图像 embedding 是否能在 corrected 6.11 NUtE 上补充现有 701 维手工特征？

这不是重新训练 CNN，也不改变当前汇报主线。当前主线仍然是：

> NUtE 高/低潜力筛查 + 连续回归排序证据。

## 实验设置

- 标签：`表型数据（6.11）(1).xlsx` 中 corrected `NUtE`
- 划分：`outputs/splits/nute_6_11_75_15_10`
- 图像：V10 / PL1，`1245` 张
- 手工特征：现有 V10/PL1 增强特征，`701` 维
- 深度特征：`torchvision ResNet18 ImageNet1K V1`，`crop` 图像模式，`512` 维 embedding
- 没有从零训练 CNN
- 回归模型候选：Ridge、BayesianRidge、SVR RBF、ExtraTrees
- 二分类模型候选：SVM linear、SVM RBF、ExtraTrees
- 模型选择：
  - 连续回归：按 5 折平均 validation RMSE 最低选择
  - high/low 二分类：按 5 折平均 validation balanced accuracy 最高选择

复现命令：

```powershell
python scripts\pretrained_embedding_probe_611.py
```

输出目录：

```text
outputs/target_probe/pretrained_embedding_probe_611/
```

## 连续回归结果

| Input matrix | Selected model | Val RMSE | Test MAE | Test RMSE | Test R2 | Test Pearson | Test Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hand_701` | `extra_trees_300_sqrt_leaf2` | `6.453` | `4.879` | `6.538` | `0.195` | `0.447` | `0.464` |
| `deep_embedding_only` | `bayesian_ridge` | `6.716` | `5.362` | `7.359` | `-0.020` | `0.145` | `0.196` |
| `hand_701_plus_deep_embedding` | `extra_trees_300_sqrt_leaf2` | `6.460` | `4.922` | `6.618` | `0.175` | `0.422` | `0.440` |

解释：

- `deep_embedding_only` 明显弱于手工特征，R2 为 `-0.020`。
- 拼接深度 embedding 后，R2 从 `0.195` 降到 `0.175`，Pearson/Spearman 也下降。
- 按“R2 提升至少 0.02 才认为有明显增益”的标准，本轮 ResNet18 crop embedding 对连续 NUtE 回归没有明显增益。

注意：这里的 `hand_701` probe baseline R2 `0.195` 与正式主线 R2 `0.188` 不完全相同，是因为本 probe 的候选池和 ExtraTrees 参数略有差异。它只用于本次三类输入矩阵的内部公平对比。

## High/Low 二分类结果

| Input matrix | Selected model | Val balanced accuracy | Test accuracy | Test balanced accuracy | Test macro-F1 | Test AUC | Train-val AUC gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hand_701` | `select80_svm_linear_c0p1` | `0.654` | `0.687` | `0.691` | `0.685` | `0.728` | `0.066` |
| `deep_embedding_only` | `select120_svm_rbf_c0p1` | `0.597` | `0.587` | `0.607` | `0.586` | `0.618` | `0.104` |
| `hand_701_plus_deep_embedding` | `extra_trees_300_leaf5` | `0.657` | `0.689` | `0.691` | `0.686` | `0.720` | `0.327` |

解释：

- `deep_embedding_only` 二分类也明显弱于手工特征。
- `hand_701_plus_deep_embedding` 的 test accuracy 只从 `0.687` 到 `0.689`，提升 `0.002`，远小于 `0.02` 阈值。
- 拼接后 AUC 从 `0.728` 降到 `0.720`，没有提升。
- 拼接后 validation-selected 模型是 ExtraTrees，train-val AUC gap `0.327`，明显比 `hand_701` SVM 的 `0.066` 大，说明它不如当前 SVM 路线稳。

## 结论

本轮 probe 的结论是：

> ResNet18 预训练 crop embedding 暂时没有给 corrected 6.11 NUtE 带来明显增益。

按预设判断标准：

- R2 没有提升 `0.02`，反而下降。
- AUC 没有提升 `0.02`，反而下降。
- Spearman 没有提升，反而下降。
- 融合矩阵的最佳二分类模型存在较大的 train-val AUC gap。

因此不建议改变当前汇报主线，也不建议把“深度学习特征”作为当前卖点。更稳妥的说法是：

> 我们尝试了预训练 ResNet18 图像 embedding 作为补充特征，但在 corrected 6.11 NUtE fixed group split 下没有稳定超过现有手工特征 + SVM/ExtraTrees 路线。当前结果说明，标准化黑底叶片图像中对 NUtE 有用的信息主要仍由颜色、植被指数和手工纹理/形态特征捕捉。

## 后续建议

暂时不要继续大规模刷 CNN 或深度模型。若后面还想探索深度特征，建议只做两个小方向：

1. 换一个更强的冻结特征提取器，如 EfficientNet-B0 或 DINOv2，但仍然只提 embedding，不从零训练。
2. 把深度 embedding 放到“田间复杂背景整株图像”任务中再评估，因为那类图像可能包含手工叶片颜色特征捕捉不到的株型、结构和背景鲁棒性信息。

当前课程汇报阶段不建议再消耗时间在 CNN 主线上。
