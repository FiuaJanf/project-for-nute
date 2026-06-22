# 基于标准化玉米叶片图像的 NUtE 高/低潜力筛查报告草稿（6.11 corrected）

## 技术摘要

本项目当前主线不再表述为“用单张叶片图像精确预测 NUtE 数值”，而是表述为：

> 标准化玉米叶片 RGB 图像中是否存在与氮利用效率 NUtE 相关的表型信号，并能否用于高/低 NUtE 潜力材料的初筛？

基于 `表型数据（6.11）(1).xlsx` 修正后的 `TotalN` 和 `NUtE` 标签，旧标签下的 NUtE `R2 0.460` 已作废，只能作为 historical / superseded 结果。当前 corrected 6.11 结果显示：NUtE 连续回归的精确数值预测能力有限，V10/PL1 单图 `R2 0.188`，但 Pearson `0.439`、Spearman `0.455` 说明图像特征与真实 NUtE 存在方向性排序信号。因此，更合适的任务形式是 NUtE 高/低潜力筛查。

在 corrected 6.11 fixed group split 下，NUtE high/low 二分类全样本 accuracy 为 `0.687`，只看高低两端材料时 accuracy 为 `0.742-0.744`。同时，连续回归预测值按训练集 median 切成 high/low 也能达到 accuracy `0.677`、AUC `0.739`，模型预测 high 组的真实 NUtE 均值为 `39.627`，预测 low 组为 `33.873`。这些证据说明 high/low 分类不是简单阈值技巧，而是有连续生物学信号支撑。

叶片氮浓度仍保留为 application line，用于田间快速氮素诊断原型；`TotalN` 保留为 comparison line，因为它受整株生物量影响更大，单张标准化叶片图像很难完整代表整株吸氮量。预训练 ResNet18 embedding probe 也已完成，结果显示深度图像 embedding 没有稳定超过 701 维手工特征，因此当前主线继续采用手工特征 + 稳健机器学习模型。

## 1. 研究问题与项目定位

老师提出的核心问题不是单纯做一个能运行的 AI demo，而是希望回答图像表型是否能反映玉米植株的氮吸收、氮利用效率或产量潜力。结合当前数据条件，本项目把问题拆成三条线：

| 目标 | 当前定位 | 汇报角色 |
| --- | --- | --- |
| Leaf nitrogen concentration | 叶片氮浓度，单位与表型 Excel 保持一致 | application line，田间快速氮素诊断原型 |
| TotalN | 植株总吸氮量或总含氮量相关指标 | comparison line，对照图像是否更能反映整株吸氮 |
| NUtE | 氮利用效率，即单位氮吸收转化为产量的能力 | main scientific line，高/低潜力筛查 |

正式汇报建议使用这句话：

> 我们不是证明图像可以精确替代实验室 NUtE 测定，而是证明标准化叶片图像中存在 NUtE 相关表型信号，并探索其用于高/低氮利用效率材料初筛的可行性。

## 2. 数据修正与结果口径

6.11 后项目使用新的表型文件：

```text
表型数据（6.11）(1).xlsx
```

该文件修正了 `TotalN` 和 `NUtE`。旧表中相关错误主要影响 rep=2 的 TotalN / NUtE 标签，因此旧标签下的 NUtE 高分不能继续作为正式结论。

必须降级为 historical / superseded 的旧结果包括：

| 旧结果 | 原数值 | 当前处理 |
| --- | ---: | --- |
| V10/PL1 tuned ExtraTrees 连续 NUtE | R2 `0.460`, RMSE `10.251` | 旧标签结果，作废 |
| regression-to-tertile 三分类 | accuracy `57.90%`, within-1 `93.71%`, QWK `0.572` | pre-6.11 historical，不作为正式结果 |
| old unseen-variety stress test | R2 `0.379`, Pearson `0.619` | 旧标签结果，作废 |

当前正式口径：

- 使用 corrected 6.11 split：`outputs/splits/nute_6_11_75_15_10`
- 使用 V10/PL1 标准化黑底叶片图像
- 使用增强 701 维手工特征
- 模型选择遵循 validation-selected，不用 test best observed 作为主结果
- 汇报时优先报告 high/low binary 和回归排序证据，而不是只报连续 R2

## 3. 数据、特征与模型方法

图像来自标准化黑色背景玉米叶片照片，文件名中解析视角、植株位置、plot、rep、nitrogen 等信息。标签通过 `plot_id + rep + nitrogen` 与表型 Excel 匹配。

为控制数据泄漏，模型划分按 `group_plot_rep_n = plot_id + rep + nitrogen` 分组。同一生物学分组下的不同视角、不同植株位置图像不会被拆到训练集和测试集两边。

主要图像特征包括：

- 颜色特征：RGB、HSV、Lab 等通道统计；
- 植被指数：NGRDI、GLI、ExG、通道比例等；
- 形态特征：mask 面积、长宽、紧致度等；
- 纹理特征：灰度、LBP 等；
- 黄化比例和颜色分布特征。

主要模型路线：

- 连续回归：ExtraTrees、Ridge、BayesianRidge、SVR 等；
- high/low 二分类：SVM、Logistic Regression、ExtraTrees、RandomForest、HistGradientBoosting；
- 深度特征 probe：不从零训练 CNN，只用 torchvision ResNet18 ImageNet 预训练模型提取 512 维 embedding；
- demo：叶氮浓度模型 + corrected NUtE demo bundle。

当前 corrected NUtE demo bundle：

```text
outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib
```

旧 bundle：

```text
outputs/final_models/nute_v10_pl1_extra_trees_1000_mf040_leaf1/model_bundle.joblib
```

只能作为 historical / superseded old-label result，不应再作为当前 demo 模型。

## 4. 叶片氮浓度 application line

叶片氮浓度仍然是最容易解释给实际使用者的应用线：用户上传标准化叶片图像后，demo 输出叶片氮浓度参考值，用于判断植株氮素状态趋势。

当前叶片氮浓度主结果：

| 任务 | 设置 | MAE | RMSE | R2 |
| --- | --- | ---: | ---: | ---: |
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | `0.168` | `0.221` | `0.207` |

解释：

- `R2 0.207` 说明模型能解释约 20% 的叶片氮浓度变异；
- 该结果适合作为趋势筛查和课程项目 demo；
- 不能说已经达到替代实验室化学测定的精度；
- 6.11 表不含叶片氮浓度列，因此叶片氮浓度结果仍来自原表型数据，定位为 application line，而不是 6.11 corrected NUtE 主线。

## 5. TotalN comparison line

`TotalN` 用作对照指标，帮助回答“单张叶片图像更能反映整株吸氮量，还是更能反映利用效率”。

当前 corrected TotalN 单图结果：

| 任务 | 设置 | MAE | RMSE | R2 |
| --- | --- | ---: | ---: | ---: |
| TotalN | V10/PL1 corrected `hybrid_vote` | `0.634` | `0.798` | `0.244` |

解释：

- TotalN 与整株生物量、株型大小、产量构成等因素有关；
- 单张标准化叶片图像缺少株高、冠层体积、整株生物量和籽粒信息；
- 因此 TotalN 不适合作为本项目核心卖点，更适合作为 comparison line。

## 6. NUtE continuous regression 有排序信号，但不适合精确测量

当前 corrected NUtE 连续回归结果：

| 任务 | 设置 | MAE | RMSE | R2 | Pearson | Spearman |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NUtE | V10/PL1 单图 corrected `extra_trees` | `4.890` | `6.565` | `0.188` | `0.439` | `0.455` |
| NUtE | corrected unseen-variety, 10 repeats | `4.949` | `6.371` | `0.170` | `0.419` | `0.427` |

解释：

- `R2 0.188` 不高，不能说模型能精确预测连续 NUtE；
- Pearson / Spearman 约 `0.42-0.46`，说明预测值和真实 NUtE 有稳定正相关；
- unseen-variety 压力测试仍保持正相关，说明该信号不是单纯记住训练样本；
- 因此连续回归的价值不是“精确测量”，而是为 high/low 筛查提供排序证据。

推荐放图：

```text
reports/figures/regression_supports_binary_screening_611/regression_true_vs_pred.png
```

## 7. 回归证据支撑 high/low 二分类

为了避免老师质疑“high/low 分类只是硬切标签碰巧对”，项目做了回归支撑二分类分析。

核心结果：

| 方法 | Accuracy | Balanced Accuracy | AUC |
| --- | ---: | ---: | ---: |
| 连续回归预测值按训练集 median 切 high/low | `0.677` | `0.678` | `0.739` |
| 专门 high/low 二分类模型 | `0.687` | `0.691` | 约 `0.728` |

这说明即使不用二分类标签专门训练，只用连续 NUtE 回归预测值，也能较好地区分高低 NUtE。

进一步看真实 NUtE 分布：

| 模型预测类别 | n | 真实 NUtE 均值 | 真实 NUtE 中位数 |
| --- | ---: | ---: | ---: |
| predicted low | `310` | `33.873` | `34.023` |
| predicted high | `310` | `39.627` | `38.585` |

模型判 high 的样本，真实 NUtE 均值比 predicted low 高 `5.754`。这比单独报告 accuracy 更有说服力，因为它说明分类结果背后确实有连续 NUtE 生物学信号支撑。

推荐放图：

```text
reports/figures/regression_supports_binary_screening_611/binary_true_nute_by_predicted_class.png
reports/figures/regression_supports_binary_screening_611/binary_high_score_bins_true_nute.png
```

## 8. 当前正式 high/low binary 筛查结果

corrected 6.11 后，正式推荐的 NUtE 分类口径是 high/low binary，而不是旧的 low/medium/high tertile 三分类。

| 设置 | 推荐模型 | Accuracy | 解释 |
| --- | --- | ---: | --- |
| median_all，全样本按训练集中位数切 high/low | `select80_svm_linear_c0p1` | `0.687` | 更严格、最适合正式汇报 |
| extreme_33，去掉中间 1/3 模糊样本 | `select80_svm_rbf_c0p1` | `0.742` | 更接近高低两端筛查 |
| extreme_25，去掉中间 50% 模糊样本 | `select80_svm_rbf_c0p1` | `0.744` | 只判断最明显高低材料 |

解释：

- 全样本 high/low 约 `68.7%`，不能夸成稳定 `0.8`；
- 高低两端筛查约 `74%`，更贴近育种初筛场景；
- random split 或 favorable extreme split 偶尔能出现 `0.8+`，但正式汇报应使用 fixed group split 的数字；
- 如果师兄的模型在同一 corrected 6.11 标签、同一 fixed group split、同一 high/low 定义下稳定达到 `0.8`，应接入当前流程做公平复现。

## 9. ResNet18 embedding probe 的负结果

为了堵上“有没有试过深度学习”的问题，项目做了小规模 pretrained image embedding probe。该实验不从零训练 CNN，而是用 ImageNet 预训练 ResNet18 提取图像 embedding，再与手工特征比较。

| 输入特征 | 回归 R2 | Spearman | 二分类 Accuracy | AUC | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| hand_701 | `0.195` | `0.464` | `0.687` | `0.728` | 当前最好 |
| deep_embedding_only | `-0.020` | `0.196` | `0.587` | `0.618` | 明显较弱 |
| hand_701_plus_deep_embedding | `0.175` | `0.440` | `0.689` | `0.720` | accuracy 微增但 AUC/R2 下降，gap 变大 |

解释：

- ResNet18 embedding 没有给 corrected 6.11 NUtE 带来稳定增益；
- 深度特征单独使用明显弱于手工特征；
- 拼接后虽然 accuracy 从 `0.687` 到 `0.689`，但提升只有 `0.002`，且 AUC 和 R2 下降；
- 因此当前不把深度学习作为主线卖点，而是作为已经排查过的 negative result。

汇报推荐说法：

> 我们不是没试深度学习，而是在当前标准化黑底叶片图像和 corrected 6.11 标签下，预训练 ResNet18 embedding 没有超过 701 维手工特征。因此当前阶段采用更稳健、可解释的手工特征 + 传统机器学习路线。

## 10. U-Net 和旧算法还有没有价值

U-Net 和早期图像处理路线仍然有价值，但定位要准确：

- 当前 corrected NUtE 单图 high/low 主线不是靠 U-Net 直接取得；
- U-Net 对叶片区域提取、复杂背景扩展和后续田间整株图像处理仍有基础价值；
- corrected group-level NUtE 中，加入 U-Net 后 R2 从 `0.197` 提高到 `0.212`，是小幅正向增益；
- 因此 U-Net 不应作为“显著提升所有结果”的卖点，而应作为图像预处理和后续田间复杂背景扩展的技术储备。

## 11. Demo 说明

当前完整 demo 文件：

```powershell
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
```

demo 支持：

- 上传单张或多张图片；
- 选择“同一植株多视角”或“同一区域多株”；
- 每张图显示原图、叶片 mask、叶氮浓度结果和 NUtE 潜力等级；
- 多图时输出综合判断；
- 在页面中展示 corrected NUtE 可信度证据卡片。

解释口径：

- 如果用户上传同一植株不同视角，综合结果表示该植株的叶片氮水平和 NUtE 潜力；
- 如果用户上传同一区域多株，综合结果表示该小区或采样区域的总体氮素状态和 NUtE 潜力；
- NUtE 参考分数不是精确测量值，核心输出是 high/low 潜力筛查。

## 12. 限制与不确定性

当前结果的边界必须讲清楚：

1. 图像是标准化黑底叶片图，不是自然田间整株冠层图。
2. NUtE 连续回归 R2 只有 `0.188`，不能说精确预测。
3. high/low 分类全样本 accuracy 为 `0.687`，只能说有初筛价值，不能说稳定达到 `0.8`。
4. 叶片氮浓度仍来自旧表型数据，6.11 corrected 文件不含该列。
5. ResNet18 embedding 没有提升，不代表所有深度学习方法都无效，只说明当前小规模 probe 下没有明显增益。
6. 当前模型仍需要跨年份、跨地点、田间复杂背景数据验证后，才能走向实际田间部署。

## 13. 最终结论

本项目已经形成从数据匹配、无泄漏划分、叶片 mask、手工特征提取、机器学习建模、回归与二分类验证、深度特征 probe 到本地 demo 的完整闭环。

最稳妥的最终结论是：

> corrected 6.11 标签下，标准化玉米叶片 RGB 图像对连续 NUtE 的精确数值预测能力有限，但存在稳定的方向性排序信号。将任务转化为 NUtE 高/低潜力筛查后，全样本 high/low accuracy 约 `68.7%`，高低两端材料筛查约 `74%`。因此，当前模型不适合替代实验室测定，但可以作为玉米氮利用效率高低潜力初筛的科研原型。

## 14. 后续工作建议

优先级建议如下：

1. 接入师兄的 high/low 二分类方法，在同一 corrected 6.11 标签、同一 fixed group split、同一 high/low 定义下公平复现。
2. 继续完善 final PPT，把回归证据、二分类结果、ResNet18 negative result 和 demo 串成一条证据链。
3. 做更多跨品种、跨年份、跨拍摄条件的泛化验证。
4. 后续如果老师给田间整株图像，再把 U-Net / segmentation / 深度特征作为复杂背景扩展方向。
5. 如能获得多光谱或高光谱数据，可进一步比较 RGB 与 NDVI、NDRE 等氮素相关波段特征的增益。

## 15. 主要证据文件

```text
CURRENT_BEST_RESULTS.md
NUTE_RESEARCH_DIRECTION.md
BINARY_EFFICIENCY_CLASSIFICATION_611.md
BINARY_SPLIT_STRATEGY_COMPARISON_611.md
NUTE_BINARY_OVERFIT_CONTROL_611.md
REGRESSION_SUPPORTS_BINARY_SCREENING_611.md
PRETRAINED_EMBEDDING_PROBE_611.md
TEACHER_FINAL_STORYLINE_611.md
FINAL_PRESENTATION_OUTLINE_611.md
PHENOTYPE_611_AUDIT.md
RUN_COMMANDS.md
```
