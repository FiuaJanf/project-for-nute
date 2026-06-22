# Teacher QA And NUtE Storyline

## 6.11 Corrected NUtE Update

The latest teacher-facing storyline is now separated into:

- `TEACHER_FINAL_STORYLINE_611.md`
- `REGRESSION_SUPPORTS_BINARY_SCREENING_611.md`

Key update:

> Use continuous NUtE regression as evidence that image features contain directional ranking signal, then present high/low NUtE classification as the practical screening task.

Current corrected headline:

- NUtE continuous regression: R2 `0.188`, RMSE `6.565`, Pearson `0.439`, Spearman `0.455`.
- Unseen-variety stress test: R2 `0.170`, Pearson `0.419`, Spearman `0.427`.
- Regression score cut by train median: accuracy `0.677`, AUC `0.739`.
- Overfit-controlled binary high/low: accuracy `0.687`; low/high extremes `0.742-0.744`.
- Predicted high samples have true NUtE mean `39.627`; predicted low samples have true NUtE mean `33.873`.

Do not claim exact NUtE measurement from images. The defensible claim is high/low potential screening supported by continuous ranking evidence.

## One-Sentence Positioning

本项目不是单纯做一个上传图片的 demo，而是在回答一个科研问题：

> 标准化玉米叶片 RGB 图像中，是否包含能够预测玉米氮利用效率 NUtE 的表型信号？

6.11 数据修正后，结论要更谨慎：标准化叶片图像对 corrected NUtE 仍有弱到中等预测信号，但不能说已经达到强预测或精确定量水平。

## Data Correction

新表：

```text
表型数据（6.11）(1).xlsx
```

修正点：

- 旧表中 `TotalN` 和 `NUtE` 有问题，主要集中在 `rep = 2`。
- 旧表 `Grain nitrogen content` 对很多样本没有等于 `Grain nitrogen concentration * Grain biomass / 100`。
- 新表的 `TotalN` 与 corrected component sum 一致，`NUtE = Yield / TotalN`。
- 6.11 表没有 `Leaf nitrogen concentration`，所以叶氮浓度应用 demo 仍基于旧完整表；TotalN 和 NUtE 必须用 6.11 表。

## Current Evidence

| Target | Role | Best Setting | MAE | RMSE | R2 |
| --- | --- | --- | ---: | ---: | ---: |
| Leaf nitrogen concentration | 应用诊断线 | R3/PL1 calibrated single-image ensemble | 0.168 | 0.221 | 0.207 |
| TotalN | 对照线 | V10/PL1 corrected `hybrid_vote` | 0.634 | 0.798 | 0.244 |
| NUtE | 科研主线 | V10/PL1 corrected `extra_trees` | 4.890 | 6.565 | 0.188 |
| NUtE | 泛化压力测试 | corrected unseen-variety, 10 repeats | 4.949 | 6.371 | 0.170 |
| NUtE | 组级 + U-Net | corrected group multi-image | 4.771 | 6.422 | 0.212 |

## Likely Teacher Questions

### 1. 之前 R2 0.460 还能用吗？

不能作为当前结果用了。那个结果基于旧 NUtE 标签，旧标签受错误 TotalN 影响。现在应该主动说明我们发现并修正了标签问题，然后重新跑了关键实验。

推荐说法：

> 我们后来发现旧表的 TotalN/NUtE 有问题，主要是 rep=2 的 Grain nitrogen content 影响了 TotalN。我们没有继续沿用旧高分，而是用 6.11 修正版重新生成 split 并重跑模型。修正后 NUtE 单图 R² 从旧的 0.460 降到 0.188，所以结论要更谨慎。

### 2. 修正后项目还有价值吗？

有，但价值从“较强预测”变成“科研探索和初筛信号”。

R² 0.188 的意思是：单张标准化 RGB 叶片图像仍能解释 corrected NUtE 约 19% 的变异。对 NUtE 这种由产量和总吸氮共同决定的复杂效率指标来说，这不是没有信号；但它也远远不到替代实测的水平。

比较稳的表述是：

> 图像中有 NUtE 相关表型信号，但当前强度有限，适合做趋势分析、高低潜力初筛和科研问题探索。

### 3. 为什么还把 NUtE 当科研主线？

因为 NUtE 更贴近老师的问题：材料吸收氮以后，能不能高效转化成产量。

不过修正后不能再说 NUtE 明显比 TotalN 更容易预测。当前 corrected TotalN R² 约 0.244，NUtE 单图 R² 约 0.188。更准确的讲法是：

- `Leaf nitrogen concentration`：应用诊断线，做缺氮趋势判断。
- `TotalN`：对照线，和整株吸氮量有关。
- `NUtE`：科研主线，因为它更贴近氮利用效率和材料筛选问题，但当前预测信号偏弱。

### 4. 未见品种结果说明什么？

corrected unseen-variety 10 次重复结果：

| Metric | Value |
| --- | ---: |
| R² | 0.170 |
| RMSE | 6.371 |
| Pearson | 0.419 |
| Spearman | 0.427 |
| QWK | 0.321 |
| leakage overlap | 0 |

这说明模型不是完全靠记住已有品种；面对训练中没见过的品种仍有正相关。但信号强度只是弱到中等，不能说泛化已经很强。

### 5. U-Net 还有没有用？

有用，但不是单图 NUtE 主模型。

6.11 corrected 组级结果：

```text
No U-Net:   R2 0.197, RMSE 6.485
With U-Net: R2 0.212, RMSE 6.422
```

所以 U-Net 在组级多图路径上仍有小幅正向增益。以后如果换成自然田间复杂背景，分割模型会更重要。

### 6. 这个 demo 该怎么讲？

demo 是两个层次：

- 叶片氮浓度：应用诊断原型，给田间缺氮趋势判断。
- NUtE：科研原型，输出低/中/高潜力更稳，不做精确连续值排名。

当前 corrected NUtE 的连续 RMSE 约 6.6，等级 QWK 约 0.35-0.40，所以 demo 里应说“潜力等级/趋势”，不要说“精确测量”。

## One-Minute Oral Version

老师，我们现在把项目主线放在 NUtE，也就是氮利用效率上，但我们先说明一个重要修正：之前表型数据里的 TotalN/NUtE 有问题，主要集中在 rep=2 的 Grain nitrogen content，所以旧的 NUtE R² 0.460 不能继续作为正式结果。

我们用 6.11 修正版重新生成 split 并重跑模型。修正后，V10/PL1 标准化叶片图像加 701 维增强特征，单图 NUtE R² 是 0.188，RMSE 约 6.565；未见品种压力测试 R² 约 0.170，Pearson 约 0.419，泄漏检查为 0。这个结果比之前保守很多，但仍说明叶片 RGB 图像里有 NUtE 相关的弱到中等表型信号。

所以我们现在不会说它能精确预测 NUtE，也不会说能替代实验室测定。更合理的定位是：叶氮浓度做应用诊断 demo，NUtE 做科研问题探索和高低潜力初筛。后续如果有自然田间整株图像，再扩展到株型、叶角和冠层结构。

## Final Reporting Boundary

推荐最终汇报结论：

> 使用 6.11 修正后的 TotalN/NUtE 标签后，标准化玉米叶片 RGB 图像对 NUtE 仍有可学习信号，但强度为弱到中等：当前最佳单图 R² 0.188，未见品种压力测试 R² 0.170、Pearson 0.419。该结果适合支撑 NUtE 潜力初筛和科研探索，但不能替代实验室测定，也不能直接外推到自然田间整株图像。
