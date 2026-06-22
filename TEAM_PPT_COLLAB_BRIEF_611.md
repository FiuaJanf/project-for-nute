# 组员协作说明：NUtE 项目精简包怎么用

## 一句话回答“最终用的是哪个文件夹”

最终材料统一看精简包里的这些目录：

- `00_final_ppt/`：当前 PPT。
- `01_read_first/`：先读这里，里面有项目口径、分工建议和框架图说明。
- `02_final_results_and_baselines/`：最终结果、基线模型对比、可直接放 PPT 的表。
- `03_raw_result_csv/`：原始结果 CSV，证明不是口说无凭。
- `04_figures_for_ppt/`：PPT 可用图。
- `05_core_code/`：关键代码和脚本。
- `06_demo_classroom_folder/NUtE_Demo_Classroom/`：课堂 demo 文件夹版，双击 `start_demo.bat`。
- `07_small_data_and_samples/`：小体积数据表和样例说明。

没有放进包里的大文件：原始图片全集、完整 `outputs/`、`重复一.rar`、PyInstaller build、exe one-folder、大量缓存。

## 分工建议

### 1. 框架图同学

看：

- `01_read_first/MODEL_FRAMEWORK_FOR_DRAWING_611.md`
- `04_figures_for_ppt/`

要画的不是复杂神经网络，而是项目工作流框架：

田间取样与二维码编号 → 标准化黑底拍照 → 6.11 corrected 表型表 → 文件名/表型匹配 → 叶片 mask → hand_701 图像特征 → group split → 基线模型比较 → Linear SVM high/low 筛查 → demo 展示。

### 2. 基线模型同学

看：

- `02_final_results_and_baselines/BASELINE_MODEL_COMPARISON_611.md`
- `03_raw_result_csv/longrun_model_search_summary.csv`
- `03_raw_result_csv/overfit_control_model_summary.csv`

任务：

- 做一张“多模型基线比较”表。
- 至少放 SVM Linear、SVM RBF、Logistic、RandomForest、ExtraTrees、XGBoost/LightGBM/CatBoost 中的几类。
- 强调 test accuracy、test AUC、train-val AUC gap、leakage count。

正式口径：

> 我们不是只跑了一个模型，而是在相同 corrected 6.11 数据、相同 V10/PL1 hand_701 特征和无泄漏 group split 下比较了多个传统机器学习基线。Linear SVM accuracy 与 RBF SVM 相同，但 train-val AUC gap 更小，因此作为正式 high/low 筛查模型。

### 3. PPT 第一部分同学：研究背景与数据来源

看：

- `02_final_results_and_baselines/CURRENT_BEST_RESULTS.md`
- `01_read_first/PROJECT_FILE_MAP_611.md`
- `02_core_story_docs/final_report_draft_611.md`

重点补：

- 老师问题：图像表型能否反映 NUtE？
- 真实实验流程：田间小区取样、二维码、标准化拍照、表型表。
- NUtE 不是图像直接生成，来自 `Yield / TotalN`。
- 图像是单株/单叶采集，标签是样品袋/小区级表型。

### 4. PPT 第二部分同学：方法路线

看：

- `01_read_first/MODEL_FRAMEWORK_FOR_DRAWING_611.md`
- `05_core_code/`
- `02_final_results_and_baselines/BASELINE_MODEL_COMPARISON_611.md`

重点补：

- mask 提取。
- hand_701 图像特征：颜色、植被指数、纹理、形态、黄化。
- group split 防止数据泄漏。
- 基线模型比较。
- 为什么当前不是 CNN 主线：ResNet18 embedding 没超过 hand_701。

### 5-6. PPT 第三部分同学：结果、demo、边界

看：

- `02_final_results_and_baselines/`
- `03_raw_result_csv/`
- `04_figures_for_ppt/`
- `06_demo_classroom_folder/NUtE_Demo_Classroom/README_课堂演示说明.txt`

重点补：

- 连续回归：有排序信号，但不能精确测量。
- high/low 筛查：全样本 accuracy 0.687，高低两端 0.742-0.744。
- repeated split、高置信筛查、未见品种、特征解释。
- demo：单张图像和同一样品袋/同一小区多图综合判断。
- 局限：0N/LN 场景较弱，多图聚合没有稳定超过单图，不替代实验室测定。

## 不要这么讲

- 不要讲旧 NUtE R2 0.460 作为当前结果。
- 不要说模型能精确测出 NUtE。
- 不要说我们的模型全面吊打所有模型。SVM RBF 的 AUC 略高，但 gap 更大。
- 不要把 demo 解释成“同一植株多视角”。正式说法是“同一样品袋/同一小区多图综合判断”。

## 最终项目定位

本项目不是证明单张叶片图像能精确测量 NUtE，而是证明在 corrected 6.11 数据下，标准化叶片图像中存在与 NUtE 相关的排序信号，可用于高/低潜力初筛。
