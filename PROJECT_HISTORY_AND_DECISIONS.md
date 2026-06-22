# Project History And Decision Log

本文档整理玉米叶片氮素项目从早期回归、三等级分类、同学 U-Net 算法接入、后续融合优化、外部算法尝试、Claude 建议反馈到最终汇报口径的完整路线。

说明：这不是逐字聊天记录，而是根据当前线程保留的上下文、之前对话中沉淀到项目文件里的结果、以及工作区现有 `md/csv/json` 输出整理的路线纪要。用途是让后续继续做项目时，不用再反复翻聊天记录和结果目录。

## 1. 当前一句话结论

当前最稳结论：

> 严格 validation-selected 口径下，U-Net mask 增强特征把三等级叶氮分类准确率从 `56.19%` 提升到 `58.89%`。

当前扩展结论：

> 如果允许把“三策略多数融合 + low-to-medium soft-score 保守改判”作为预定义固定算法，则 validation-selected 同族规则达到 `61.27%`，探索性 fixed final 最高达到 `61.43%`。

必须一起说明：

- 5 折 test 是同一批 `126` 个 group 重复评估，pooled `630` 行不是独立样本。
- 60% 左右准确率的 95% CI 半宽约 `+/-8.5` 个百分点。
- 因此 `58.89%`、`61.27%`、`61.43%` 的小差异不能讲成统计显著突破。

## 2. 数据和评估协议

目标列：

```text
Leaf nitrogen concentration
```

基础数据规模：

- 图像行数：`9896`
- group 数：`1259`
- 品种数：`200`
- 叶氮目标范围：`0.620` 到 `2.280`
- 全局三分位阈值约：`1.206`、`1.442`
- medium 区间宽度约：`0.236`

固定 75/15/10 group split：

| Fold | Train rows | Val rows | Test rows | Train groups | Val groups | Test groups |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7415 | 1490 | 991 | 944 | 189 | 126 |
| 2 | 7418 | 1487 | 991 | 944 | 189 | 126 |
| 3 | 7427 | 1478 | 991 | 944 | 189 | 126 |
| 4 | 7424 | 1481 | 991 | 944 | 189 | 126 |
| 5 | 7414 | 1491 | 991 | 944 | 189 | 126 |

关键方法学口径：

- 每个 fold 的 low/medium/high 阈值只从 train target 计算。
- validation 只用于模型/规则选择。
- test 只用于最终评估。
- 之后发现 5 折 test group 完全相同，所以有效独立 test group 是 `126`，不是 `630`。

## 3. 早期路线：连续叶氮回归

项目最开始做的是连续叶氮浓度回归。

早期发现：

- `R3 / PL1` 是最强单视角/单植株组合。
- 单视角回归最强 R2 大约 `0.20`。
- 增强手工特征、hybrid ensemble 后，固定 test 五折 ensemble R2 也只有约 `0.20`。

早期代表结果：

| 阶段 | 结果 |
|---|---|
| R3/PL1/all 单视角 | R2 约 `0.205` |
| color_texture 单 split | R2 约 `0.258` |
| enhanced/hybrid five-fold ensemble | R2 约 `0.201` |

当时形成的判断：

- RGB 图像对连续叶氮浓度的信号较弱。
- 连续回归在汇报上不好讲。
- 因此转向 low/medium/high 三等级分类，把连续目标降维成更可汇报的问题。

这个判断也对应用户之前准备汇报中的核心句：

> 回归 R2 只有约 `0.207`，但三分类能做到约 `56%`，所以从“做不了的连续预测”转成“可以讲的等级筛查”。

## 4. 旧算法三分类路线

三等级任务定义：

- 用 train 中的叶氮三分位数切成 `low / medium / high`。
- 训练分类器预测三档。

早期单图分类：

- R3/PL1 手工特征 + SVC hard-vote，准确率约 `52.1%`。
- 增强手工特征 + 多分辨率 SVC + random subspace，准确率约 `52.8%`，Macro-F1 约 `52.3%`。
- ResNet18 ImageNet 迁移特征没有提升。
- XGBoost / LightGBM 这类树模型整体不如 SVC。

group-level 旧算法：

第一版 group 聚合：

- 聚合 R1/R3/V5/V10、PL1/PL2 多视角特征。
- 加 cross-view statistics 和增强手工特征。
- pre-refit group ensemble validation-selected 约 `53.5%`。

refit-after-validation 旧正式基线：

- 输出目录：`outputs/nitrogen_level_classifier/group_ensemble_refit_optimization`
- 模型：`weighted_val_top9`
- 特征数：`2715`
- Accuracy：`0.5619047619`
- Macro-F1：`0.5513679560`

这个 `56.19%` 是后续所有优化的旧正式基线。

## 5. 同学 U-Net 算法接入

用户提供了同学的 U-Net/新算法代码，位于：

```text
classmate/
```

核心处理：

- 训练/继续训练 U-Net mask。
- 生成 U-Net mask 增强特征缓存。
- 将 U 特征作为旧 group-level SVC 特征的增强特征，而不是让 U 算法单独挑战旧算法。

关键缓存和权重：

```text
outputs/classmate_unet_weights_continued_lr3e4_e8/best_unet.pt
outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features.csv
```

重要解释：

> “不要让 U 算法单独挑战旧算法，而是把 U 算法变成旧算法的增强特征”，意思是：U-Net 不作为最终分类器单独输出 low/medium/high，而是提取 mask/形态/概率相关特征，和旧算法的颜色、纹理、多视角 group 特征合并，再交给原来更稳的 SVC ensemble 学习。

严格 U-feature 正式结果：

- 输出目录：`outputs/nitrogen_level_classifier/group_ensemble_refit_unet_t052_unetonly_cwide_accselect_rankacc`
- 模型：`hard_all`
- Accuracy：`0.5888888889`
- Macro-F1：`0.5862349717`
- 相比旧正式基线：`+2.70` 个百分点

这就是最稳、最严格的 U 算法贡献。

## 6. U 特征后续调参和负结果

在 U 特征基础上尝试了很多分支，主要结论如下。

有效或接近有效：

- `t052` 阈值、`unet_only`、`cwide`、accuracy selection 是最稳组合。
- `kmid2`、`kcombo` 等不同 SVC k 值集合有互补性。
- `regmeta_small9` 将连续回归 OOF 预测作为 meta feature，有一定互补性。

没有带来稳定提升的方向：

- U mask delta 特征：没有提升。
- all-views / all-plants U 特征直接并入：没有超过 t052 单缓存主线。
- view_plant / group_stats 聚合：没有稳定提升。
- refined mask、probability 特征、raw/cross-only 组合：没有超过主线。
- mixed XGB/LGB、CatBoost、FLAML：明显低于 SVC。
- ordinal SVC 或 regular ordinal SVC：没有超过普通三分类 SVC。
- random subspace 继续扩展：没有突破当前上限。

典型负结果：

| 分支 | 结果 |
|---|---:|
| ordinal_cwide | `50.32%` |
| regular_ordinal_cwide | `55.71%` |
| CatBoost probe | `51.75%` |
| FLAML | `49.68%` |
| TabPFN k128/256 CPU | `52.54%` |
| TabPFN k500 CPU | `52.38%` |
| AutoGluon TL90 | `51.27%` |
| PLS-DA | `53.49%` |

## 7. 外部算法路线

### TabPFN

过程：

- 先安装并尝试运行 TabPFN。
- 中间需要 Hugging Face license/token，用户按提示完成网页登录和 token 保存。
- 后续 CPU 跑通。

结果：

- `tabpfn_k128_256_e2_cpu`：Accuracy `52.54%`，Macro-F1 `51.92%`
- `tabpfn_k500_e2_cpu`：Accuracy `52.38%`，Macro-F1 `51.13%`

结论：

- TabPFN 在该数据和特征上没有超过旧算法，更没有超过 U-feature SVC。

### AutoGluon

输出目录：

```text
outputs/nitrogen_level_classifier/group_autogluon_t052_tl90_accselect
```

结果：

- Accuracy：`51.27%`
- Macro-F1：`50.79%`

结论：

- AutoGluon 的 tabular 模型低于旧 SVC。

### PLS / PLS-DA / Regression

PLS-DA：

- 输出目录：`outputs/nitrogen_level_classifier/group_plsda_t052_logreg_svc_lda_accselect`
- Accuracy：`53.49%`
- Macro-F1：`53.29%`

连续回归再切档：

- 输出目录：`outputs/nitrogen_level_classifier/group_regression_to_level_t052_pls_svr_tree_accselect`
- validation-selected：Accuracy `52.54%`，Macro-F1 `48.70%`
- exploratory best observed：Accuracy `55.08%`，Macro-F1 `51.53%`

validation score threshold calibration：

- 输出目录：`outputs/nitrogen_level_classifier/group_regression_to_level_calibrated_t052_pls_svr_tree_mf1select`
- validation-selected：Accuracy `52.86%`，Macro-F1 `51.07%`
- exploratory best observed：Accuracy `55.40%`，Macro-F1 `53.93%`
- QWK 仍低于当前 fusion。

结论：

- “连续回归 -> 切档”没有超过分类/fusion。
- 回归 within-1 虽高，但容易把 low/high 压到 medium。
- 不能只用 within-1 证明回归排序更好，必须同时看 QWK、balanced accuracy 和 per-class recall。

## 8. 融合路线

三条互补策略：

- `kmid2_hard`：SVC hard-vote，k 值集合 `120,160,240,320,480,600,800`。
- `kcombo_hard`：SVC hard-vote，k 值集合 `120,160,240,320,480,600,800,1000,1400`。
- `regmeta_small9_hard`：小型 SVC 成员池，加连续回归 OOF meta feature。

多数融合：

- 输出目录：`outputs/nitrogen_level_classifier/group_strategy_fusion_kmid2_kcombo_regmeta_accselect`
- 模型：`fusion_majority_all`
- Accuracy：`60.48%`
- Macro-F1：`60.18%`
- 相比旧正式基线：`+4.29` 个百分点

fixed fusion validation-auto：

- 输出目录：`outputs/nitrogen_level_classifier/group_strategy_fusion_softscore_grid_fixedselect_kmid2_kcombo_regmeta_accselect`
- 模型：`fusion_majority_else_soft_bothweighted_m1p0`
- Accuracy：`60.95%`
- Macro-F1：`60.63%`

low-to-medium soft-score 保守改判：

- 输出目录：`outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect`
- validation-auto 同族规则：`fusion_low_to_medium_soft_mean_m1p0`
- Accuracy：`61.27%`
- Macro-F1：`60.92%`

当前探索性最高 fixed final：

- 模型：`fusion_low_to_medium_soft_mean_m0p85`
- Accuracy：`61.43%`
- Macro-F1：`61.06%`
- 规则：先做三策略多数投票，只允许在 soft-score margin 足够大时把 low 改成 medium。

注意：

- `61.27%` 是 validation-selected 同族规则。
- `61.43%` 是 fixed candidate 的探索最高，不是 validation 自动选出来的。
- `61.27%` 与 `61.43%` 相差很小，约等于 pooled 630 里多对 1 个，不能讲成显著差异。

## 9. Claude 建议与我们的实测回应

### 第一轮 Claude 反馈

Claude 的核心判断：

- 模型可能已经学到一定排序。
- 当前 59% 左右受三分位硬切档影响。
- 630 pooled 行不是独立样本，有效 N 是 126。
- 应该补 within-1、QWK、边界距离等 ordinal 诊断。
- 建议尝试 regression-to-cut、PLS、selective/conformal、多视角 MIL、深度迁移特征。

我们采纳并验证：

- 有效 N=126 判断成立。
- 错误主要相邻错成立。
- 错误样本确实更靠近 train tertile 边界。
- 新增脚本：`analyze_ordinal_nitrogen_diagnostics.py`
- 输出目录：`outputs/nitrogen_level_classifier/ordinal_diagnostics`

当前最佳 fixed fusion ordinal 诊断：

| 指标 | 数值 |
|---|---:|
| Accuracy | `61.43%` |
| Macro-F1 | `61.09%` |
| Within-1 | `91.75%` |
| QWK | `0.478` |
| Ordinal MAE | `0.468` |
| 错误中相邻错占比 | `78.60%` |
| 错误样本边界距离中位数 | `0.0550` |
| 正确样本边界距离中位数 | `0.1097` |

我们修正的地方：

- Claude 说 regression-to-cut 当时没试过，这对旧包可能成立，但后续我们已经补跑。
- regression-to-cut 和 PLS/PLS-DA 没有超过分类/fusion。

### 第二轮 Claude 反馈

Claude 进一步指出：

- 回归可能不是不行，而是阈值切错了。
- 应该在 validation 预测分数上标定两个 cutpoint。
- 不能只看 within-1，因为全猜 medium 也会虚高。
- 应该看 QWK、balanced recall、per-class recall。

我们再次补跑：

- 在 `optimize_group_regression_to_level_nitrogen.py` 中加入 validation score threshold calibration。
- 结果 validation 上升，但 test 没提升。

标定回归结果：

| 方法 | Accuracy | Macro-F1 | QWK |
|---|---:|---:|---:|
| calibrated regression validation-selected | `52.86%` | `51.07%` | `0.360` |
| calibrated regression exploratory best | `55.40%` | `53.93%` | `0.383` |
| current fixed fusion | `61.43%` | `61.09%` | `0.478` |

结论：

- 阈值标定这个合理假设已经试过。
- 它没有救活回归路线。
- 回归 within-1 高不能单独解释为排序更好。

## 10. Validation-selected 口径继续优化尝试

用户追问：在 validation-selected 口径下还能不能继续提高？

我们尝试：

1. 已有候选按 validation accuracy / balanced accuracy / macro-F1 分别重选。
2. 每折单独按本折 validation 选候选。
3. 重跑 `low-to-medium` fixed fusion，用 macro-F1 作为 selection metric。

结果：

- 已有 low-to-medium 规则按不同 validation 指标选，最高仍约 `61.27%`。
- 每折单独选反而降到约 `60.95%`。
- macro-F1 selection 重跑版仍为 `61.27%`。

输出目录：

```text
outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_mf1select
```

结论：

- validation-selected 口径当前没有再提高。
- 当前 validation-selected 最高仍是 `61.27%`。

## 11. 当前可汇报口径

最稳正式口径：

```text
旧正式基线 56.19% -> 严格 U-feature validation-selected 58.89%
```

扩展优化口径：

```text
预定义 low-to-medium fixed fusion validation-selected: 61.27%
探索性 fixed final: 61.43%
```

推荐汇报文字：

> 在严格 validation-selected 口径下，U-Net mask 增强特征将三等级叶氮分类准确率从 `56.19%` 提升到 `58.89%`。进一步采用三策略固定融合与保守 low-to-medium soft-score 改判后，validation-selected 同族规则达到 `61.27%`，探索性 fixed final 达到 `61.43%`。考虑到 test 实际只有 `126` 个独立 group，这一扩展结果应作为探索性优化，而不是统计显著突破。

方法论亮点：

> 当前最佳 fixed fusion 的 within-1 accuracy 为 `91.75%`，QWK 为 `0.478`，错误中约 `78.60%` 是相邻等级错误。误分样本明显更贴近三分位边界，说明该任务存在连续叶氮被硬切成三档后的量化不确定性。

## 12. 已经不建议继续刷的方向

不建议继续投入的方向：

- 在当前固定 126 个 test group 上继续排列 SVC 融合规则。
- 继续刷 low-to-medium margin 网格。
- 继续把 regression-to-cut 当主模型。
- 继续试 PLS/PLS-DA。
- 继续试普通 AutoML，如 FLAML、AutoGluon、CatBoost、TabPFN。
- 继续用 ImageNet ResNet18 这类通用迁移特征直接拼表格。

原因：

- 这些路线都已经实测过，没有超过当前 U-feature SVC/fusion 主线。
- 当前差异已经小于有效 N=126 下的不确定性。
- 继续在 test 上看 best observed 容易形成 test-set overfitting。

## 13. 如果后续还要继续，最值得做什么

按优先级：

1. Grouped repeated / nested CV
   - 目的不是抬高分数，而是给出更诚实的 mean +/- CI。
   - 可以解决反复盯同一批 126 test group 的问题。

2. Selective prediction / conformal interval
   - 在边界附近输出 low-medium 或 medium-high 区间，或者选择 abstain。
   - 报自信子集准确率和覆盖率。
   - 更适合“部署时诚实表达不确定性”。

3. 多视角 MIL / attention pooling
   - 现在 group 特征是先均值聚合，可能丢掉“哪片叶最有信息”的结构。
   - 可以用视图级 7415 行训练，再 group-aware 聚合。
   - 这是现有数据内最值得尝试的未充分探索方向。

4. 原图深度/迁移特征
   - 例如 DINOv2 / CLIP / 农业预训练 backbone 抽 embedding。
   - 需要原始图像和 GPU。
   - 这是最可能真正抬高天花板的方向，但成本最高。

## 14. 关键文件索引

当前结果说明：

```text
CURRENT_BEST_RESULTS.md
```

复现说明：

```text
REPRODUCE_FOR_TEAM.md
reproduce_best_results.ps1
```

关键结果总表：

```text
outputs/nitrogen_level_classifier/u_algorithm_optimization_key_results.csv
```

ordinal 诊断：

```text
analyze_ordinal_nitrogen_diagnostics.py
outputs/nitrogen_level_classifier/ordinal_diagnostics/ORDINAL_DIAGNOSTICS.md
outputs/nitrogen_level_classifier/ordinal_diagnostics/ordinal_diagnostics_summary.csv
```

旧正式基线：

```text
outputs/nitrogen_level_classifier/group_ensemble_refit_optimization
```

严格 U-feature 正式结果：

```text
outputs/nitrogen_level_classifier/group_ensemble_refit_unet_t052_unetonly_cwide_accselect_rankacc
```

当前 low-to-medium fusion：

```text
outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect
```

macro-F1 selection retry：

```text
outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_mf1select
```

回归再切档：

```text
outputs/nitrogen_level_classifier/group_regression_to_level_t052_pls_svr_tree_accselect
```

validation 标定回归：

```text
outputs/nitrogen_level_classifier/group_regression_to_level_calibrated_t052_pls_svr_tree_mf1select
```

PLS-DA：

```text
outputs/nitrogen_level_classifier/group_plsda_t052_logreg_svc_lda_accselect
```

AutoGluon：

```text
outputs/nitrogen_level_classifier/group_autogluon_t052_tl90_accselect
```

TabPFN：

```text
outputs/nitrogen_level_classifier/group_tabpfn_unet_t052_k128_256_e2_cpu
outputs/nitrogen_level_classifier/group_tabpfn_unet_t052_k500_e2_cpu
```

复现包：

```text
D:\CodexSpace\outputs\corn_nitrogen_repro_package_20260612_230731.zip
```

## 15. 结果速查表

| 路线 | 口径 | Accuracy | Macro-F1 | 备注 |
|---|---|---:|---:|---|
| 旧 group refit | validation-selected | `56.19%` | `55.14%` | 旧正式基线 |
| U-feature formal | validation-selected | `58.89%` | `58.62%` | 最稳正式提升 |
| 三策略 majority fusion | fixed exploratory | `60.48%` | `60.18%` | kmid2 + kcombo + regmeta |
| fixed fusion auto | validation-selected fixed family | `60.95%` | `60.63%` | 排除 val-fit meta learners |
| low-to-medium auto | validation-selected fixed family | `61.27%` | `60.92%` | 当前 validation-selected 最高 |
| low-to-medium final | fixed exploratory | `61.43%` | `61.06%` | 当前探索最高 |
| regression-to-cut | validation-selected | `52.54%` | `48.70%` | 未超过旧基线 |
| regression-to-cut | exploratory best | `55.08%` | `51.53%` | 未超过旧基线 |
| calibrated regression | validation-selected | `52.86%` | `51.07%` | 阈值标定未救活 |
| calibrated regression | exploratory best | `55.40%` | `53.93%` | 仍低于旧基线 |
| PLS-DA | validation-selected | `53.49%` | `53.29%` | 停 |
| AutoGluon | validation-selected | `51.27%` | `50.79%` | 停 |
| TabPFN k128/256 | validation-selected | `52.54%` | `51.92%` | 停 |
| TabPFN k500 | validation-selected | `52.38%` | `51.13%` | 停 |

## 16. 最终决策状态

当前建议保留三条叙事：

1. 严格主结果：`56.19% -> 58.89%`
2. 扩展优化：validation-selected fixed fusion `61.27%`，探索 fixed final `61.43%`
3. 方法论诊断：within-1 `91.75%`，QWK `0.478`，错误贴近边界，有效 N=126

当前不建议继续把目标设为“再刷出一点点 accuracy”。如果后续继续做，优先把目标改成：

- 更诚实的评估协议；
- 不确定性表达；
- 多视角 MIL；
- 更强原图特征。

## 17. NUtE 科研主线调整（pre-6.11 historical）

> 注意：本节记录的是 6.11 表型修正前的历史探索结果。表中的 `R2 0.460` 及相关旧标签结果均已被 6.11 corrected 标签重跑结果 superseded，不能作为当前正式结论。

结合老师提出的“图像/株型能否反映氮吸收和氮利用效率”问题，以及当前数据补跑结果，项目主线建议从单纯叶片氮浓度预测调整为：

> 标准化玉米叶片 RGB 图像能否预测氮利用效率 NUtE？

当前证据：

| Target | 设置 | MAE | RMSE | R2 |
|---|---|---:|---:|---:|
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | `0.168` | `0.221` | `0.207` |
| TotalN | R3/PL1 single-image five-fold | `0.475` | `0.617` | `0.222` |
| NUtE | R3/PL1 single-image, per-fold validation-selected | `7.822` | `10.524` | `0.424` |
| NUtE | R3/PL1 single-image, global validation-selected `tree_vote` | `7.710` | `10.379` | `0.440` |
| NUtE | V10/PL1 single-image, global validation-selected `extra_trees` | `7.624` | `10.325` | `0.452` |
| NUtE | V10/PL1 single-image, tuned `extra_trees_1000_mf040_leaf1` | `7.670` | `10.251` | `0.460` historical / superseded |
| NUtE | group multi-image, no U-Net | `7.768` | `10.613` | `0.414` |
| NUtE | group multi-image, with U-Net | `7.712` | `10.516` | `0.425` |

决策：

- `NUtE` 作为科研汇报主线。
- `Leaf nitrogen concentration` 作为田间快速诊断 demo 线。
- `TotalN` 作为对照线，不再作为核心卖点。
- NUtE 单图当时主结果采用 V10/PL1 增强 701 维特征和 tuned `extra_trees_1000_mf040_leaf1`；6.11 corrected 后该结论已降级为 historical / superseded。
- U-Net/mask/组级多图特征继续保留，因为它们在 NUtE 组级路径上已有小幅正向增益；但当前单图主结果不是由 U-Net 取得。
- 汇报时必须说明当前图像是黑色背景标准化叶片图，不是自然田间整株图像，避免把结论夸大成完整田间株型识别。

视角筛查补充：

- 普通 106 维特征下，`V10/PL1` 与 `R3/PL1` 最强，R2 均约 `0.411`。
- `PL1` 明显强于 `PL2`。
- 增强 701 维特征后，`V10/PL1` extra_trees 在旧标签下提升到 R2 `0.452`，超过旧 `R3/PL1` tree_vote 的 R2 `0.440`；该判断现在只作为 pre-6.11 historical 记录。

## 18. NUtE tuned ExtraTrees 小幅优化（pre-6.11 historical）

> 注意：本节为旧标签探索记录，`0.452 -> 0.460` 的提升已经被 6.11 corrected 标签重跑结果 superseded。

在 V10/PL1 增强 701 维特征基础上，补跑了面向表格特征的现代树模型与 ExtraTrees 小网格：

```text
scripts/nute_booster_experiments.py
```

试验范围：
- LightGBM
- XGBoost
- CatBoost
- HistGradientBoosting
- ExtraTrees max_features / n_estimators / min_samples_leaf 小网格
- train-fold SelectKBest + ExtraTrees

主要结果：

| Target | 设置 | MAE | RMSE | R2 | 说明 |
|---|---|---:|---:|---:|---|
| NUtE | V10/PL1 baseline `extra_trees` | `7.624` | `10.325` | `0.452` | 旧 V10 基线 |
| NUtE | V10/PL1 tuned `extra_trees_1000_mf040_leaf1` | `7.670` | `10.251` | `0.460` | historical / superseded old-label result |

解释：
- 这次在旧标签下是小幅稳定优化：R2 从 `0.452` 到 `0.460`，RMSE 从 `10.325` 到 `10.251`；6.11 corrected 后不能再作为正式数字。
- LightGBM/XGBoost/CatBoost 没有在连续 NUtE 回归上超过 tuned ExtraTrees。
- `select100_extra_trees_700_mf040_leaf1` 的等级筛查 QWK 可到 `0.605`，但连续 R2 没赢，因此只作为后续“高/低 NUtE 潜力筛查”方向，不替代主回归模型。
- demo 的 NUtE bundle 已切到：

```text
outputs/final_models/nute_v10_pl1_extra_trees_1000_mf040_leaf1/model_bundle.joblib
```

## 19. NUtE 未见品种泛化检查

为了回答老师可能追问的“模型是不是记住了品种/材料，而不是学到可迁移的图像表型信号”，新增了严格未见品种压力测试：

```text
scripts/nute_unseen_variety_check.py
```

协议：
- 输入仍然是 V10/PL1 增强 701 维特征。
- 目标为 `NUtE`。
- 按 `variety` 划分，测试品种完全不进入训练或验证。
- 10 次重复；每次约 20% 品种作为测试，15% 作为验证。
- 同时检查 `variety` 和 `group_plot_rep_n` 是否有 train/val/test 重叠。

主要结果：

| 设置 | MAE | RMSE | R2 | Pearson | Spearman | QWK |
|---|---:|---:|---:|---:|---:|---:|
| V10/PL1 tuned ExtraTrees，未见品种 10 次重复 | `7.784` | `10.537` | `0.379` | `0.619` | `0.615` | `0.590` |

补充：
- `max_leakage_overlap = 0`，没有检测到品种或 group 泄漏。
- dummy baseline 的 R2 接近 0，说明主模型不是只靠均值预测。
- 未见品种 R2 低于旧标签固定 group split 的 `0.460`（historical / superseded），说明新材料泛化确实更难。
- 但 R2 `0.379`、Pearson `0.619` 仍是正信号，可以在汇报中说“标准化叶片图像对 NUtE 有可迁移的表型信号”，不能说已经完成自然田间整株泛化。

输出目录：

```text
outputs/target_probe/nute_unseen_variety_check/
```

## 20. 6.11 表型数据修正与 NUtE 结果降级

用户后来上传了新的修正表：

```text
表型数据（6.11）(1).xlsx
```

审计结果见：

```text
PHENOTYPE_611_AUDIT.md
```

关键发现：
- 新旧表的 `plot_id + rep + nitrogen` 键完全重合，都是 1260 行，无重复键。
- 6.11 表只包含 `Yield`、`TotalN`、`NUtE`，不包含叶/茎/籽粒氮浓度。
- 旧表 `TotalN` 和 `NUtE` 的错误主要集中在 `rep = 2`。
- 旧表中 `Grain nitrogen content` 对很多样本没有等于 `Grain nitrogen concentration * Grain biomass / 100`。
- 新表 `NUtE = Yield / TotalN`，且 `TotalN` 与 corrected component sum 一致。

因此旧 NUtE 结果：

```text
V10/PL1 tuned ExtraTrees: R2 0.460, RMSE 10.251  # historical / superseded old-label result
```

必须视为作废或历史错误标签结果，不能再作为当前主结论。

6.11 corrected 重跑结果：

| Target | 设置 | MAE | RMSE | R2 | 说明 |
|---|---|---:|---:|---:|---|
| TotalN | V10/PL1 corrected `hybrid_vote` | `0.634` | `0.798` | `0.244` | corrected 对照 |
| NUtE | V10/PL1 corrected `extra_trees` | `4.890` | `6.565` | `0.188` | corrected 单图主结果 |
| NUtE | corrected unseen-variety 10 repeats | `4.949` | `6.371` | `0.170` | Pearson `0.419`，QWK `0.321` |
| NUtE | group no U-Net corrected | `4.855` | `6.485` | `0.197` | 组级对照 |
| NUtE | group + U-Net corrected | `4.771` | `6.422` | `0.212` | U-Net 小幅增益 |

决策：
- 后续 `NUtE` 和 `TotalN` 必须使用 6.11 corrected 数据。
- `Leaf nitrogen concentration` 仍使用旧完整表，因为 6.11 表不包含该列。
- `corn_nitrogen_ai/metadata.py` 已改成按目标自动选表：`NUtE`/`TotalN` 选最新 6.11 表，叶氮浓度选旧完整表。
- demo 的 NUtE bundle 已切换到：

```text
outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib
```

新的汇报口径：

> 标准化叶片图像对 corrected NUtE 仍有弱到中等信号，但不能说强预测；适合科研探索和高低潜力初筛，不适合精确定量。
