# Web GPT 项目总览与上传说明（6.11 corrected）

请先阅读本文件，再阅读 PPT、报告草稿和结果证据文件。本项目是课程/科研原型项目，目标不是证明图像能精确替代实验室测定，而是回答：

> 标准化玉米叶片 RGB 图像中是否存在与氮利用效率 NUtE 相关的表型信号，并能否用于高/低潜力材料初筛？

## 1. 项目定位

- **科研主线**：NUtE 高/低潜力筛查。NUtE 表示 nitrogen utilization efficiency，即植株把吸收的氮转化为产量的效率，更贴近资源利用效率和育种筛选问题。
- **应用线**：Leaf nitrogen concentration（叶片氮浓度）。更适合田间氮素诊断 demo。
- **对照线**：TotalN。保留用于对比，但不作为核心卖点，因为单张标准化叶片图像很难完整代表整株总吸氮量。

所有当前正式结果均采用 **6.11 corrected 表型数据**。不要使用旧的 NUtE `R² 0.460` 作为当前结果。

## 2. 数据与任务

- 图像：标准化黑底玉米叶片 RGB 图片，主线使用 V10/PL1。
- 表型：6.11 corrected 表型表。
- 分组：使用 `group_plot_rep_n` 做 fixed group split，避免同一生物学分组跨训练/验证/测试集。
- 当前叙事重点：图像信号可以支持 NUtE 高/低潜力初筛，但不适合精确数值测量。

## 3. 当前正式结果口径

连续 NUtE 回归只能说明存在方向性/排序信号，不能包装成精确预测：

- continuous regression：`R² 0.188`，`RMSE 6.565`，`Pearson 0.439`，`Spearman 0.455`
- unseen-variety stress test：`R² 0.170`，`RMSE 6.371`，`Pearson 0.419`，泄漏重叠 `0`

高/低二分类更适合初筛任务：

- overfit-controlled all-sample high/low accuracy：`0.687`
- low/high extremes accuracy：约 `0.742-0.744`
- train-val AUC gap：约 `0.066`
- leaking group count：`0`

回归支撑二分类可信度：

- regression score cut high/low：accuracy `0.677`，AUC `0.739`
- binary predicted high 的真实 NUtE 均值高于 predicted low：`39.627 vs 33.873`

深度学习对照：

- ResNet18 pretrained embedding 没有超过 hand_701 手工特征路线。
- U-Net 组级路线有小幅增益：group-level R² `0.197 -> 0.212`，但不足以改变主线。

## 4. 方法路线

核心流程：

1. 标准化玉米叶片图像
2. 文件名解析
3. 表型数据匹配
4. 叶片 mask
5. 701 维图像特征（颜色、植被指数、纹理、形态、黄化比例等）
6. fixed group split
7. 连续回归验证排序信号
8. high/low 二分类用于初筛
9. Web demo 展示上传、mask、叶氮预测、NUtE 潜力等级和可信度证据链

## 5. 汇报时的谨慎表述

推荐说法：

> corrected 6.11 后，单张标准化叶片图像对 NUtE 精确数值预测能力有限，但存在可学习的排序信号。因此本项目更适合定位为 NUtE 高/低潜力初筛工具，而不是替代实验室测定的精确 NUtE 预测工具。

不要说：

- “模型能精确预测 NUtE”
- “稳定达到 0.8”
- “旧 R² 0.460 是当前结果”
- “深度学习是主线”

## 6. 建议 GPT 帮忙做什么

请重点帮助：

- 评价科研问题是否成立，叙事是否严谨。
- 优化 5-8 分钟汇报讲稿。
- 准备老师可能问的科学问题和答辩回答。
- 解释 NUtE、R²、RMSE、Pearson、AUC、accuracy、过拟合、数据泄漏等概念。
- 检查 PPT 是否存在口径不严谨或结果夸大的地方。
- 帮助把“弱回归 + 中等分类 + 无泄漏/泛化检查”的证据链讲清楚。

## 7. 推荐上传文件

如果最多只能上传 25 个文件，请优先上传 `web_gpt_upload_611` 文件夹中的全部文件。该文件夹已经按阅读顺序编号。

最少上传版本：

1. `00_READ_FIRST_PROJECT_BRIEF.md`
2. `01_final_presentation.pptx`
3. `02_final_report_draft_611.md`
4. `03_current_best_results.md`
5. `11_binary_classification_summary.md`
6. `13_regression_supports_binary_screening.md`
7. `15_unseen_variety_check.md`
8. `17_pretrained_embedding_probe.md`
9. `18_full_demo_app.py`

完整 25 文件版本见上传包目录。
