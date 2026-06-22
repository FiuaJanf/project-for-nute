# Report Assets Plan

用途：给后续课程汇报、PPT 和老师问答准备图表素材。原则是先回答科研问题，再展示 demo；不要把标准化叶片图像结果夸大成自然田间整株模型。

## 1. 核心故事页

标题建议：

> 标准化玉米叶片 RGB 图像能否预测氮利用效率 NUtE？

一页逻辑：

```text
老师的问题：图像/株型能否反映氮吸收和氮利用效率
我们的数据：黑色背景标准化玉米叶片图像 + 表型 Excel
我们的比较：Leaf nitrogen concentration / TotalN / NUtE
当前结论：6.11 修正后，NUtE 仍有弱到中等图像信号，但不能包装成强预测
边界：不是自然田间整株模型，不替代实验室测定
```

## 2. 必备结果表

表名：三个氮素目标的可预测性比较

来源：
- `CURRENT_BEST_RESULTS.md`
- `NUTE_RESEARCH_DIRECTION.md`
- `PHENOTYPE_611_AUDIT.md`
- `outputs/target_probe/nute_611_unseen_variety_check/metrics_summary.json`

建议列：

| Target | 数据/设置 | MAE | RMSE | R2 | 汇报角色 |
|---|---|---:|---:|---:|---|
| Leaf nitrogen concentration | R3/PL1 calibrated single-image ensemble | 0.168 | 0.221 | 0.207 | 应用诊断线 |
| TotalN | V10/PL1 6.11 corrected `hybrid_vote` | 0.634 | 0.798 | 0.244 | 对照线 |
| NUtE | V10/PL1 6.11 corrected `extra_trees` | 4.890 | 6.565 | 0.188 | 科研主线 |
| NUtE | V10/PL1 6.11 corrected unseen-variety | 4.949 | 6.371 | 0.170 | 泛化压力测试 |
| NUtE | group + U-Net 6.11 corrected | 4.771 | 6.422 | 0.212 | 多图路线 |

## 3. 算法优化路径图

图名：数据修正前后 NUtE 结果变化

建议做成横向箭头或柱状图：

```text
旧标签 V10/PL1 tuned ExtraTrees
R2 0.460  （作废/仅作错误标签示例）
        ↓  6.11 修正 TotalN / NUtE
corrected V10/PL1 extra_trees
R2 0.188
        ↓  多图 + U-Net
corrected group + U-Net
R2 0.212
```

讲法：这页要主动体现科研诚实性：发现标签问题后没有继续沿用高分，而是重跑并降低结论强度。

## 4. 泛化检查图表

表名：固定 group split 与未见品种 split 对比

| 评估口径 | R2 | RMSE | Pearson | 说明 |
|---|---:|---:|---:|---|
| 固定 group split | 0.188 | 6.565 | 可省略 | corrected 当前主结果 |
| 未见品种 10 次重复 | 0.170 | 6.371 | 0.419 | 测试品种不进训练，泄漏重叠 0 |

讲法：未见品种没有崩成 0，说明仍有可迁移信号；但强度有限，只能说弱到中等。

## 5. NUtE 等级筛查页

来源：
- `outputs/target_probe/nute_level_classification/NUTE_LEVEL_CLASSIFICATION.md`
- `CURRENT_BEST_RESULTS.md`

建议展示：
- corrected booster run: best checked QWK about 0.40
- corrected unseen-variety run: QWK about 0.321
- within-1 仍较高，但低/中/高三分类不能说可靠

讲法：不要说模型能精确分三档；更稳的表述是“高/低 NUtE 潜力初筛有探索价值，中间档存在边界模糊”。

## 6. 特征解释页

来源：
- `outputs/target_probe/nute_level_classification/FEATURE_EXPLAINABILITY.md`

建议图表：
- 按 color / texture / shape 分组的平均重要性排名
- 标出稳定进入 top-20 的颜色特征，例如 `f_index_g_ratio_skew`

讲法：当前树模型主要使用颜色、颜色分布和植被指数信号；这是模型解释，不是因果证明。

## 7. Demo 展示页

建议截图：
- 多图上传页面
- 每张图的原图和 mask/增强预览
- 叶片氮浓度结果
- NUtE 潜力等级结果
- 同一植株/同一小区模式选择

讲法：
- 叶片氮浓度：应用诊断原型
- NUtE：科研原型，输出低/中/高潜力更合适
- 多张同一植株图片：综合为该植株氮素状态
- 多个植株图片：综合为该小区/区域水平

## 8. 方法流程图

建议流程：

```text
图片文件名解析
  → plot / rep / nitrogen / view / plant
表型 Excel 匹配
  → Leaf N / TotalN / NUtE
黑背景叶片 mask
  → 颜色、植被指数、纹理、形态、黄化比例
无泄漏分组划分
  → fixed group split + unseen-variety stress test
模型训练
  → ExtraTrees / tree_vote / group route + U-Net
输出
  → 连续 NUtE + 低/中/高潜力
```

## 9. 老师可能追问的备用页

需要准备的问题：
- 为什么 NUtE 比 TotalN 更值得作为科研主线？
- 旧标签 historical R2 0.460 算不算高，为什么 6.11 后不能再作为正式结果？
- 为什么未见品种 R2 下降到 0.379 仍有意义？
- U-Net 为什么还有用？
- 为什么不是直接预测自然田间整株？
- 这个模型能不能代替实验室测氮？

具体回答见：

```text
TEACHER_QA_AND_STORYLINE.md
```
