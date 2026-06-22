# 精简项目包文件地图

## 最终 PPT

- `00_final_ppt/ppt+photos.pptx`

这是当前正式 PPT。后续修改从这里开始。

## 先读文件

- `01_read_first/TEAM_PPT_COLLAB_BRIEF_611.md`
- `01_read_first/MODEL_FRAMEWORK_FOR_DRAWING_611.md`
- `01_read_first/PROJECT_FILE_MAP_611.md`

这三个文件用于分工、画框架图和理解包内文件。

## 结果与基线

- `02_final_results_and_baselines/BASELINE_MODEL_COMPARISON_611.md`
- `02_final_results_and_baselines/CURRENT_BEST_RESULTS.md`
- `02_final_results_and_baselines/LONGRUN_ACCURACY_BOOST_SUMMARY.md`
- `02_final_results_and_baselines/ACCURACY_BOOST_SUMMARY.md`

其中 `BASELINE_MODEL_COMPARISON_611.md` 最适合直接做 PPT 的“多模型基线比较”页。

## 原始 CSV

- `03_raw_result_csv/longrun_model_search_summary.csv`
- `03_raw_result_csv/overfit_control_model_summary.csv`
- `03_raw_result_csv/repeated_group_split_summary.csv`
- `03_raw_result_csv/selective_prediction_summary.csv`
- `03_raw_result_csv/unseen_variety_binary_metric_summary.csv`
- `03_raw_result_csv/top_features_stability.csv`

这些表用于证明结果是真实跑出来的，不是只写在 PPT 里。

## PPT 可用图

- `04_figures_for_ppt/`

包含模型对比、过拟合诊断、高置信筛查、repeated split、特征重要性等图。

## 核心代码

- `05_core_code/full_demo_app.py`
- `05_core_code/demo_app.py`
- `05_core_code/corn_nitrogen_ai/`
- `05_core_code/scripts/`

只放最终 demo 和结果复现/打包相关代码，不放所有旧实验脚本。

## 小数据与样例

- `07_small_data_and_samples/表型数据（6.11）(1).xlsx`
- `07_small_data_and_samples/sample_images/`

这里只放 corrected 表型表和少量演示图，不放原始图像全集。

## 课堂 demo

- `06_demo_classroom_folder/NUtE_Demo_Classroom/start_demo.bat`

双击即可启动 demo。这个文件夹包含运行所需模型和样例图。

## 被排除的大文件

这些没有放进组员包：

- `outputs/` 完整目录：约 34GB，训练缓存和中间结果太多。
- `重复一/`：约 17GB。
- `重复一.rar`：约 15GB。
- `image/` 原始图片全集：约 300MB。
- `dist/NUtE_Demo_EXE/`：约 394MB，exe 备用包太大。
- `build/`：PyInstaller 中间产物。
- `_torch_cache/`：深度模型缓存。
- `.git/`、`.codex/`、`__pycache__`、临时上传包。
