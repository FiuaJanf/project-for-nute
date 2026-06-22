# 给 ChatGPT 的项目读取说明

我的玉米叶片图像 NUtE 项目完整文件已经同步到 GitHub。

## 1. 请优先读取这个私密工作仓库

完整项目仓库：

https://github.com/FiuaJanf/project-for-nute

这是私密仓库，里面包含当前项目的主要代码、表型数据、标准化叶片图像、关键模型、关键实验结果和项目文档。

如果你可以通过 GitHub 连接器访问仓库，请优先读取这个仓库，而不是只根据我上传的零散文件判断项目。

建议优先阅读这些文件：

- `README.md`
- `PRIVATE_DATA_MANIFEST.md`
- `CURRENT_BEST_RESULTS.md`
- `final_report_draft_611.md`
- `TEAM_PPT_COLLAB_BRIEF_611.md`
- `MODEL_FRAMEWORK_FOR_DRAWING_611.md`
- `BASELINE_MODEL_COMPARISON_611.md`
- `REGRESSION_SUPPORTS_BINARY_SCREENING_611.md`
- `SELECTIVE_AND_REPEATED_EVIDENCE_611.md`
- `PRETRAINED_EMBEDDING_PROBE_611.md`
- `RUN_COMMANDS.md`

关键代码主要在：

- `full_demo_app.py`
- `corn_nitrogen_ai/`
- `scripts/`

关键结果主要在：

- `outputs/target_probe/binary_nute_611_v10_pl1_overfit_control/`
- `outputs/accuracy_boost_611/`
- `outputs/accuracy_boost_longrun_611/`
- `outputs/accuracy_overhaul_611/`
- `outputs/final_models/`

## 2. 公开仓库是脱敏版，不是完整项目

公开仓库：

https://github.com/FiuaJanf/nute-corn-leaf-image-project

这个仓库已经清理过，不包含课题组数据、模型、图片、表型 Excel 和实验结果 CSV。它只适合给外部人员看代码结构和脱敏说明，不适合作为完整项目分析来源。

## 3. 当前项目主线

当前正式主线是：

> 基于 corrected 6.11 表型数据，研究标准化玉米叶片 RGB 图像能否用于 NUtE 高/低潜力初筛。

不要把项目表述为“精确预测 NUtE 数值”。目前连续回归精度有限，但存在排序信号，因此更适合 high/low 筛查。

正式口径：

- NUtE 是科研主线；
- Leaf N 是应用诊断线；
- TotalN 是对照线；
- Demo 是 NUtE 高/低潜力筛查工作台，不是实验室测定替代品。

## 4. 注意不要使用旧结果

不要把旧的 pre-6.11 NUtE `R² 0.460` 当成当前正式结果。

当前项目统一使用 6.11 corrected 表型数据和 corrected 结果口径。

## 5. 如果需要帮我做汇报或答辩准备

请围绕以下逻辑组织：

1. 数据来自田间取样、标准化拍照和表型测定；
2. 图像与表型通过文件名、样品信息和 corrected 6.11 表型表匹配；
3. 连续 NUtE 回归说明图像中存在弱到中等排序信号；
4. high/low 二分类更符合育种和材料初筛场景；
5. 过拟合控制、repeated group split、未见品种检查和特征消融共同证明结果不是简单过拟合；
6. ResNet18 embedding 没有超过 hand_701，因此当前保留可解释手工特征路线；
7. 结论要谨慎：适合高/低潜力初筛，不适合精确数值测量，也不能替代实验室测定。

## 6. 数据隐私提醒

`project-for-nute` 是私密仓库，包含课题组项目数据，不要建议公开其中的原始图像、表型表、模型文件或预测结果。

如果需要开源，请以脱敏公开仓库 `nute-corn-leaf-image-project` 为基础。
