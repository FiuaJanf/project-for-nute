# NUtE 补充证据链实验总览（6.11 corrected）

本轮没有继续大规模刷模型，而是固定当前主线模型与数据口径，补充四类更适合科研汇报的证据：

- target：`NUtE`
- data：`6.11 corrected`
- view/plant：`V10/PL1`
- main classifier：`select80_svm_linear_c0p1`
- task：`median_all` high/low screening

核心目的不是把 accuracy 硬刷高，而是回答老师可能关心的四个问题：

1. 高置信筛查是不是比强行给所有样本下结论更合适？
2. 换一批 leakage-free group split 后结果还稳不稳？
3. 新品种完全没见过时 high/low 筛查还能不能保持信号？
4. 模型主要依赖哪些图像表型，错误又集中在哪里？

## 1. Fixed Split 高置信筛查

输出目录：

```text
outputs/target_probe/selective_prediction_nute_611/
```

方法：

- 不训练新模型；
- 使用 overfit-controlled `median_all` 模型的 train/val/test high-score；
- 每个 fold 用 validation split 确定置信度阈值；
- 再把该阈值应用到 test split；
- 置信度定义为 `abs(high_score - 0.5)`。

核心结果：

| 目标覆盖率 | 实际测试覆盖率 | 样本数 | Accuracy | Balanced Acc | AUC | pred-high precision | pred-low precision |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 23.1% | 143 | 0.755 | 0.746 | 0.731 | 0.759 | 0.750 |
| 30% | 34.2% | 212 | 0.745 | 0.740 | 0.747 | 0.742 | 0.750 |
| 40% | 44.2% | 274 | 0.759 | 0.760 | 0.761 | 0.728 | 0.795 |
| 50% | 51.8% | 321 | 0.757 | 0.761 | 0.763 | 0.705 | 0.813 |
| 100% | 100.0% | 620 | 0.687 | 0.691 | 0.727 | 0.613 | 0.761 |

解释：

- 全样本 high/low accuracy 是 `0.687`。
- 只对约 `40%-50%` 高置信样本输出判断时，accuracy 提升到约 `0.757-0.759`。
- 这个结果适合支撑“高置信初筛工具”的定位：模型先筛出更可靠的一批材料，其余样本标为不确定。
- 不能把它说成所有样本稳定 0.76；这是 selective prediction 策略下的覆盖率-准确率权衡。

关键图：

```text
outputs/target_probe/selective_prediction_nute_611/figures/selective_accuracy_vs_coverage.png
outputs/target_probe/selective_prediction_nute_611/figures/selective_precision_vs_coverage.png
```

## 2. Repeated Group Split 稳定性检查

输出目录：

```text
outputs/target_probe/repeated_group_split_nute_611/
```

方法：

- 固定模型，不做模型搜索；
- 重复生成 `30` 次 leakage-free group split；
- 每次按 group 做 75/15/10 train/validation/test；
- 每次用 train split 的 NUtE median 定义 high/low；
- 检查 test accuracy、AUC、Pearson、Spearman 的分布；
- 所有重复中 leakage group count 总计为 `0`。

核心结果：

| Metric | Mean | Std | Median | Q10 | Q90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| accuracy | 0.676 | 0.029 | 0.680 | 0.639 | 0.704 |
| balanced_accuracy | 0.676 | 0.029 | 0.680 | 0.640 | 0.704 |
| macro_f1 | 0.676 | 0.029 | 0.680 | 0.638 | 0.704 |
| auc | 0.689 | 0.035 | 0.692 | 0.650 | 0.735 |
| score_true_pearson | 0.410 | 0.044 | 0.410 | 0.366 | 0.469 |
| score_true_spearman | 0.390 | 0.046 | 0.390 | 0.335 | 0.447 |

解释：

- repeated split 平均 accuracy `0.676`，接近 fixed split 正式值 `0.687`。
- AUC 平均 `0.689`，Pearson 平均 `0.410`，说明换划分后仍能看到正向排序信号。
- 结论不是“很强”，而是“稳定存在但强度有限”。

关键图：

```text
outputs/target_probe/repeated_group_split_nute_611/figures/repeated_group_split_metric_distribution.png
outputs/target_probe/repeated_group_split_nute_611/figures/repeated_group_split_auc_gap.png
```

## 3. Repeated Split 下的高置信筛查

输出目录：

```text
outputs/target_probe/repeated_selective_prediction_nute_611/
```

方法：

- 每一次 repeated group split 都重新训练同一个 classifier；
- 每次用 validation confidence 定阈值；
- 再在 test split 上评估不同覆盖率的 selective prediction。

核心结果：

| 目标覆盖率 | 平均实际覆盖率 | Acc mean | Acc std | Acc Q10 | Acc Q90 | AUC mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20% | 20.9% | 0.688 | 0.080 | 0.571 | 0.794 | 0.662 |
| 30% | 30.3% | 0.691 | 0.054 | 0.623 | 0.764 | 0.676 |
| 40% | 39.9% | 0.700 | 0.043 | 0.630 | 0.742 | 0.684 |
| 50% | 48.9% | 0.701 | 0.045 | 0.644 | 0.750 | 0.691 |
| 60% | 59.7% | 0.695 | 0.042 | 0.647 | 0.744 | 0.695 |
| 100% | 100.0% | 0.676 | 0.029 | 0.639 | 0.704 | 0.689 |

解释：

- fixed split 里的 0.757-0.759 高置信准确率偏乐观；
- repeated split 后，高置信 40%-50% 覆盖平均约 `0.700-0.701`，仍高于全覆盖 `0.676`；
- 因此可以说高置信策略有稳定增益，但不应夸大成稳定 0.76。

关键图：

```text
outputs/target_probe/repeated_selective_prediction_nute_611/figures/repeated_selective_accuracy_by_coverage.png
outputs/target_probe/repeated_selective_prediction_nute_611/figures/repeated_selective_precision_by_coverage.png
```

## 4. 未见品种 high/low 与高置信筛查

输出目录：

```text
outputs/target_probe/unseen_variety_binary_selective_nute_611/
```

方法：

- 与连续 unseen-variety 检查一致，测试品种完全不进入训练；
- 每次约 20% 品种作为 test，15% 品种作为 validation；
- 共 `10` 次重复；
- 使用 train variety 的 group median 定义 high/low；
- variety/group leakage overlap 总计为 `0`。

全覆盖结果：

| Accuracy | Balanced Acc | Macro-F1 | AUC | Pearson(score, NUtE) | Spearman(score, NUtE) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.674 ± 0.024 | 0.675 ± 0.024 | 0.674 ± 0.024 | 0.697 ± 0.031 | 0.408 | 0.396 |

高置信结果：

| 目标覆盖率 | 平均实际覆盖率 | Acc mean | Acc std | AUC mean |
| ---: | ---: | ---: | ---: | ---: |
| 20% | 19.2% | 0.711 | 0.073 | 0.711 |
| 30% | 27.5% | 0.712 | 0.049 | 0.710 |
| 40% | 36.7% | 0.705 | 0.040 | 0.709 |
| 50% | 46.2% | 0.702 | 0.043 | 0.707 |
| 100% | 100.0% | 0.674 | 0.024 | 0.697 |

解释：

- 未见品种 high/low accuracy 约 `0.674`，与 repeated group split 全覆盖 `0.676` 很接近；
- 高置信未见品种样本能提高到约 `0.71`；
- 这说明信号不是完全依赖记住训练品种，但新材料泛化强度仍有限。

关键图：

```text
outputs/target_probe/unseen_variety_binary_selective_nute_611/figures/unseen_variety_selective_accuracy_by_coverage.png
outputs/target_probe/unseen_variety_binary_selective_nute_611/figures/unseen_variety_binary_accuracy_distribution.png
```

## 5. 特征组消融：模型主要看什么？

输出目录：

```text
outputs/target_probe/feature_group_ablation_nute_611/
```

方法：

- 固定模型家族：`SelectKBest(k <= 80) + linear SVM C=0.1`；
- 固定 5 折 corrected 6.11 split；
- 比较 all_701、颜色、植被指数、纹理、形态、绿度/黄化相关组合。

核心结果：

| Feature set | Features | Test Acc | Test AUC | Val Acc | Train-Val AUC Gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| color_rgb_hsv_lab | 161 | 0.687 | 0.742 | 0.654 | 0.054 |
| all_701 | 701 | 0.687 | 0.728 | 0.653 | 0.066 |
| color_plus_indices | 470 | 0.687 | 0.722 | 0.653 | 0.058 |
| vegetation_indices | 309 | 0.687 | 0.711 | 0.656 | 0.065 |
| greenness_yellow_index | 133 | 0.687 | 0.708 | 0.656 | 0.065 |
| color_plus_texture | 382 | 0.682 | 0.753 | 0.652 | 0.076 |
| texture_gabor_lbp_glcm | 221 | 0.647 | 0.692 | 0.577 | 0.123 |
| shape_mask_geometry | 10 | 0.500 | 0.519 | 0.576 | 0.014 |

解释：

- 颜色组单独达到 full model 同级 accuracy，并且 AUC 更高；
- 植被指数、绿度/黄化相关特征也能接近 full model；
- 纹理有一定信号，但明显弱于颜色/指数；
- 形态几何特征基本接近随机，说明当前标准化单叶图像中 NUtE 信号主要不是叶片轮廓形态。

汇报口径：

> 在当前标准化黑底叶片图像中，NUtE high/low 筛查主要依赖叶色、色彩分布和绿度/黄化相关指数，形态轮廓信息贡献较弱。这与氮利用效率可能通过叶片生理状态、颜色和衰老程度间接反映的生物学解释相符。

关键图：

```text
outputs/target_probe/feature_group_ablation_nute_611/figures/feature_group_test_accuracy_auc.png
outputs/target_probe/feature_group_ablation_nute_611/figures/feature_group_train_val_auc_gap.png
```

## 6. 错误样本分析：模型错在哪里？

输出目录：

```text
outputs/target_probe/error_analysis_nute_611/
```

核心结果：

| 指标 | 数值 |
| --- | ---: |
| test N | 620 |
| fixed split accuracy | 0.687 |
| error rate | 0.313 |
| correct samples mean distance to threshold | 6.104 |
| error samples mean distance to threshold | 4.209 |
| correct samples median distance to threshold | 4.700 |
| error samples median distance to threshold | 3.363 |

按氮处理：

| Treatment | N | Accuracy | Error rate |
| --- | ---: | ---: | ---: |
| 0N | 165 | 0.582 | 0.418 |
| LN | 190 | 0.605 | 0.395 |
| HN | 265 | 0.811 | 0.189 |

解释：

- 错样本平均离 high/low 阈值更近，说明主要困难来自中间边界材料；
- 这支持高置信筛查策略：离边界远、模型更有把握的样本更适合自动给判断；
- 0N 和 LN 比 HN 难，说明不同氮处理条件下模型难度不均，不能直接说已经具备田间稳健部署能力。

关键图：

```text
outputs/target_probe/error_analysis_nute_611/figures/error_rate_by_threshold_distance.png
outputs/target_probe/error_analysis_nute_611/figures/distance_to_threshold_correct_vs_error.png
outputs/target_probe/error_analysis_nute_611/figures/accuracy_by_nitrogen.png
outputs/target_probe/error_analysis_nute_611/figures/score_vs_true_nute_correctness.png
```

## 7. 分氮处理诊断：0N/LN 能不能靠校准救回来？

输出目录：

```text
outputs/target_probe/nitrogen_treatment_diagnostic_nute_611/
```

方法：

- 固定 V10/PL1 hand-crafted 特征和当前主线分类器；
- 比较三种策略：
  - `global_model_default_0p5`：当前全局模型，默认 0.5 high-score 阈值；
  - `global_model_treatment_calibrated_threshold`：同一全局模型，但每个氮处理用 validation 选择单独阈值；
  - `treatment_specific_model`：每个氮处理单独训练模型；
- 同时补充一个诊断任务：每个氮处理内部按本处理 train median 定义相对 high/low。

全局 high/low 标签下的测试结果：

| Treatment | Global 0.5 Acc | Per-N calibrated Acc | Per-N model Acc | Global 0.5 AUC | Per-N model AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0N | 0.582 | 0.545 | 0.491 | 0.560 | 0.490 |
| LN | 0.605 | 0.584 | 0.568 | 0.667 | 0.609 |
| HN | 0.811 | 0.781 | 0.811 | 0.843 | 0.852 |

处理内部相对 high/low 标签下的测试结果：

| Treatment | Accuracy | Balanced Acc | AUC |
| --- | ---: | ---: | ---: |
| 0N | 0.533 | 0.543 | 0.506 |
| LN | 0.589 | 0.598 | 0.619 |
| HN | 0.804 | 0.804 | 0.832 |

解释：

- 0N/LN 的弱表现不能通过简单分氮处理阈值校准解决；
- 分氮处理单独训练也没有改善 0N/LN，说明瓶颈更像是这两个处理下图像表型与 NUtE 的关系更弱或更混杂；
- HN 无论全局标签还是处理内标签都保持较高水平，说明模型在高氮环境下更容易识别 NUtE 高/低。

汇报口径：

> 分氮处理诊断显示，模型在 HN 条件下表现稳定较好，但 0N 和 LN 条件下难度明显更高；简单阈值校准或分处理训练不能解决这个问题。因此当前结论不能说各氮处理条件完全一致稳健，后续需要重点增加或改进 0N/LN 条件下的表型信息。

关键图：

```text
outputs/target_probe/nitrogen_treatment_diagnostic_nute_611/figures/treatment_strategy_accuracy.png
outputs/target_probe/nitrogen_treatment_diagnostic_nute_611/figures/treatment_strategy_balanced_accuracy.png
outputs/target_probe/nitrogen_treatment_diagnostic_nute_611/figures/within_treatment_accuracy.png
```

## 8. 多图 / group-level high-score 聚合

输出目录：

```text
outputs/target_probe/group_level_score_aggregation_nute_611/
```

方法：

- 使用已有 all views/all plants 图像级特征缓存；
- 训练固定图像级模型；
- 对同一 `group_plot_rep_n` 的多张图像 high-score 做聚合；
- 聚合策略包括 mean、median、vote、confidence-weighted mean、max-confidence；
- 与当前正式 V10/PL1 single-image hand_701 主线作参照。

主要结果：

| Source | Feature set | Aggregation | Images/group | Accuracy | Balanced Acc | AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| V10/PL1 baseline | hand_701 | single image | 1.0 | 0.687 | 0.691 | 0.728 |
| all views image model | regular | median score | 7.9 | 0.684 | 0.687 | 0.706 |
| all views image model | regular + U-Net | vote fraction | 7.9 | 0.684 | 0.687 | 0.691 |
| all views image model | regular + U-Net | mean score | 7.9 | 0.684 | 0.687 | 0.683 |
| all views image model | regular | mean score | 7.9 | 0.679 | 0.683 | 0.703 |

解释：

- 多图聚合没有超过当前 V10/PL1 单图主线；
- 约 7.9 张图/组的 all-views 聚合能接近主线 accuracy，但 AUC 通常更低；
- U-Net 增强特征在这个 high/low 聚合实验中没有带来明确提升；
- 因此 demo 可以支持多图上传和组级展示，但不能宣称“上传更多图一定更准”。

汇报口径：

> 多图聚合实验说明，在当前 corrected 6.11 NUtE high/low 任务上，简单把多视角 high-score 做平均、投票或置信度加权，并没有稳定超过 V10/PL1 单图主线。多图模式更适合作为实际使用形态和辅助展示，而不是当前正式结果的性能提升点。

关键图：

```text
outputs/target_probe/group_level_score_aggregation_nute_611/figures/group_aggregation_accuracy_auc.png
outputs/target_probe/group_level_score_aggregation_nute_611/figures/group_aggregation_top_policies.png
```

## 总体结论

这轮补充实验让项目主线更稳，但也更克制：

- 图像对 NUtE 的连续精确预测能力有限；
- high/low 筛查比精确数值预测更符合当前数据能力；
- 高置信策略能提升可靠性，但需要接受覆盖率下降；
- repeated group split 和 unseen-variety high/low 检查都支持信号不是单次划分偶然出现；
- 特征消融说明主要信号来自颜色、绿度、黄化和植被指数，而不是不可解释的黑箱；
- 错误分析说明边界样本和部分氮处理条件仍是主要风险。
- 分氮处理诊断进一步说明 0N/LN 是当前薄弱场景，不能说各氮水平完全同等稳健；
- 多图聚合没有稳定超过 V10/PL1 单图主线，因此多图 demo 应定位为组级展示和辅助判断，而不是性能提升承诺。

最终推荐表述：

> corrected 6.11 后，单张标准化玉米叶片图像不能精确替代 NUtE 实测，但其中存在稳定、可解释、具有一定跨品种迁移性的 NUtE 排序信号。当前最合理的应用定位是 NUtE 高/低潜力初筛，尤其适合对高置信样本优先推荐复测或保留，而不是直接给所有样本做精确数值测量。
