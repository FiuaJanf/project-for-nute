# Web GPT 学习包阅读说明（6.11 corrected 最新版）

请先读本文件，再读 PPT、报告草稿和证据文件。

本项目当前主线不是“精确预测 NUtE 数值”，而是：

> 标准化玉米叶片 RGB 图像中是否存在与氮利用效率 NUtE 相关的表型信号，并能否用于高/低潜力材料初筛？

## 一句话定位

- **科研主线**：NUtE 高/低潜力筛查。
- **应用线**：Leaf nitrogen concentration，用于田间叶氮诊断 demo。
- **对照线**：TotalN，用于比较，不作为核心卖点。
- **正式数据口径**：全部使用 `6.11 corrected` 表型数据。
- **不要使用旧结果**：旧 NUtE `R² 0.460` 已作废，只能作为 historical/superseded。

## 当前正式结果口径

连续回归只能说明存在方向性/排序信号，不能包装成精确预测：

- NUtE continuous regression：`R² 0.188`，`RMSE 6.565`，`Pearson 0.439`，`Spearman 0.455`
- unseen-variety continuous check：`R² 0.170`，`RMSE 6.371`，`Pearson 0.419`，leakage overlap `0`

high/low 二分类更适合当前任务：

- fixed group split all-sample high/low accuracy：`0.687`
- low/high extremes accuracy：`0.742-0.744`
- overfit-controlled train-val AUC gap：约 `0.066`
- leaking group count：`0`

最近补充的证据链：

- repeated group split：accuracy `0.676 ± 0.029`，AUC `0.689 ± 0.035`，Pearson `0.410 ± 0.044`
- repeated selective prediction：40%-50% 高置信样本 accuracy 约 `0.700-0.701`
- unseen-variety high/low：full accuracy `0.674 ± 0.024`，AUC `0.697 ± 0.031`，高置信约 `0.71`
- feature ablation：颜色/绿度/黄化信号最强，shape 单独较弱
- error analysis：错误样本更靠近 high/low 阈值；0N/LN 比 HN 更难
- group-level multi-image：多图聚合接近但未超过 V10/PL1 单图主线

## 推荐阅读顺序

1. `00_READ_FIRST_LEARNING_BRIEF_611.md`：本说明。
2. `01_final_presentation_updated_evidence.pptx`：当前汇报 PPT。
3. `02_final_report_draft_611.md`：完整报告草稿。
4. `03_final_presentation_outline_611.md`：PPT 页纲和讲法。
5. `04_teacher_final_storyline_611.md`：给老师讲的主线口径。
6. `05_current_best_results.md`：当前结果速查。
7. `06_selective_and_repeated_evidence_611.md`：最近新增证据链，最重要。
8. `07_regression_supports_binary_screening_611.md`：为什么回归能支撑 high/low 分类。
9. `08-13`：二分类、过拟合、数据修正、深度学习对照和复现命令。
10. `16-24`：demo 与关键实验脚本，用于检查方法细节。

## 希望 Web GPT 帮忙做什么

请优先帮助：

- 帮学生理解 NUtE、TotalN、Leaf N 的区别。
- 解释 R²、RMSE、Pearson、Spearman、accuracy、AUC、过拟合、数据泄漏、group split。
- 检查 PPT 和答辩表述是否夸大。
- 帮助把“弱连续回归 + 中等 high/low 分类 + 高置信筛查 + 无泄漏/未见品种/特征解释”的证据链讲清楚。
- 准备老师可能追问：为什么不用 CNN、为什么不是精确测量、0.687 有没有价值、0.8 能不能说、0N/LN 为什么弱、多图上传有没有提高。

## 谨慎表达

可以说：

> 图像对 NUtE 存在稳定但有限的排序信号，更适合做高/低潜力初筛，而不是替代实验室测定。

不要说：

- “模型能精确预测 NUtE”
- “稳定达到 0.8”
- “多图上传一定更准”
- “深度学习显著提升”
- “旧 R² 0.460 是当前结果”
