# 项目结构索引

这个文件用来说明当前项目哪些文件最重要，哪些只是历史或临时输出，方便后续交给组员或老师查看。

## 一、核心代码

```text
corn_nitrogen_ai/
```

核心功能都在这个包里：

| 文件 | 作用 |
|---|---|
| `metadata.py` | 扫描图片、解析文件名、读取 Excel、匹配标签 |
| `features.py` | 叶片 mask、颜色/纹理/形态/植被指数/黄化比例/LBP 特征 |
| `splits.py` | 按生物学分组生成无数据泄露划分 |
| `train_ml.py` | 传统机器学习训练，包含当前主模型 `hybrid_vote` |
| `run_split_folds.py` | 按固定 train/val/test 五折训练和测试 |
| `analyze_predictions.py` | 残差分析、按氮处理统计误差、五折集成 |
| `train_final_model.py` | 用全部 R3/PL1 数据训练最终 demo 模型 |
| `train_group_aggregate.py` | 多图聚合模型 |
| `train_cnn.py` | CNN 图像回归 baseline |
| `predict.py` | 对新图片做预测 |

## 二、顶层入口脚本

顶层 `.py` 文件大多是给命令行使用的轻量入口，真正逻辑在 `corn_nitrogen_ai/` 里。

| 文件 | 作用 |
|---|---|
| `check_dataset.py` | 检查数据匹配 |
| `run_baseline.py` | 单次传统 ML 训练 |
| `run_experiments.py` | 批量视角/特征实验 |
| `make_splits.py` | 生成五折划分 |
| `run_split_folds.py` | 跑固定五折 |
| `analyze_predictions.py` | 残差与集成 |
| `run_group_aggregate_folds.py` | 多图聚合五折 |
| `run_cnn.py` | CNN baseline |
| `train_final_model.py` | 训练最终 demo 模型 |
| `predict_image.py` | 单图预测 |
| `demo_app.py` | 保留的轻量本地网页 demo |
| `full_demo_app.py` | 完整项目工作台：总览、预测、实验结果、方法解释、文件入口 |
| `nitrogen_level_classifier.py` | 新增高中低氮分类实验，不替换原来的浓度回归模型 |
| `optimize_true_nitrogen_levels.py` | 真实叶片氮浓度三档分类优化搜索，按验证集选择候选模型 |
| `optimize_true_nitrogen_levels_from_regression.py` | 先回归真实浓度、再用验证集阈值转三档的对照实验 |
| `ensemble_true_nitrogen_levels.py` | 真实浓度三档 SVM 集成优化实验 |
| `nitrogen_level_demo_app.py` | 新增等级分类网页 demo，同时展示真实浓度三档和 0N/LN/HN 处理识别 |
| `make_final_report.py` | 生成中文报告草稿 |

## 三、数据文件

| 路径 | 说明 |
|---|---|
| `image/` | 当前图片数据目录 |
| `表型数据最终版.xlsx` | 当前主要表型数据表，包含叶片氮浓度 |
| `image/表型数据.xlsx` | 旧表型文件，信息较少 |
| `重复一.rar` | 原始压缩包，很大，只作为备份 |
| `重复一/` | 解压出的历史原始数据目录 |

## 四、最重要的输出结果

推荐保留这些输出，它们是当前报告和 demo 依赖的结果。

| 路径 | 说明 |
|---|---|
| `outputs/splits/leaf_nitrogen_concentration_75_15_10/` | 无数据泄露五折划分 |
| `outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/` | 当前主模型五折结果 |
| `outputs/analysis/leaf_nitrogen_r3_pl1_hybrid_vote_ensemble/` | 当前主模型残差分析和五折集成 |
| `outputs/optimization/calibration_candidate_analysis/` | 校准五折集成分析，当前最好评估结果 |
| `outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/` | 当前网页 demo 默认模型 |
| `outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote/` | 旧版单模型 demo 备份 |
| `outputs/nitrogen_level_classifier/` | 高中低氮分类实验结果和 demo 模型 |
| `outputs/nitrogen_level_classifier/true_level_svm_ensemble/` | 当前最好的真实浓度三档分类优化结果 |
| `outputs/nitrogen_level_classifier/true_level_svc_tuning/` | 单模型 SVM 真实浓度三档分类优化结果 |
| `outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/` | 多图聚合增强实验 |
| `outputs/cnn/` | CNN 对照实验 |
| `outputs/optimization/` | 审查后新增的可选优化实验结果，当前未超过主模型 |

## 五、临时或历史输出

这些目录主要是调试、早期实验或中间对比结果。它们不影响当前 demo 和主报告，后续如果需要节省磁盘空间，可以在确认后清理。

```text
outputs/debug_hybrid_limit160/
outputs/debug_model_search_limit160/
outputs/smoke/
outputs/smoke_feature_set/
outputs/smoke_random/
outputs/experiments_smoke/
outputs/cnn_smoke/
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_slow_all/
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_slow_color_texture/
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_models/
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_stable/
outputs/five_fold_75_15_10_leaf_nitrogen_concentration_model_search/
```

我没有直接删除这些目录，因为里面有实验过程记录；如果要清理磁盘，建议先压缩或确认老师/组员不需要复现实验过程。

## 六、推荐阅读顺序

1. `README.md`
2. `PROJECT_GUIDE.md`
3. `EXPERIMENT_RESULTS.md`
4. `reports/final_report_draft.md`
5. `RUN_COMMANDS.md`

## 七、当前中文 demo 和完整工作台

轻量 demo 双击：

```text
start_demo.bat
```

或者运行：

```powershell
python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser
```

完整项目工作台双击：

```text
start_full_demo.bat
```

或者运行：

```powershell
python -B full_demo_app.py --host 127.0.0.1 --port 8770 --open-browser
```

默认模型：

```text
outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib
```
