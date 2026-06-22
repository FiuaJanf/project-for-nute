# 玉米叶片氮素等级分类复现说明

这个压缩包用于复现当前项目里的“真实叶氮三等级分类”实验。原始图片数据没有放进包里；包内只包含代码、固定划分、必要缓存特征、U-Net 权重、关键结果表和诊断说明。

## 1. 环境安装

建议使用 Python 3.10+。在项目根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements-reproduce.txt
```

如果只复现最终采用的分类结果，不需要安装 TabPFN、CatBoost、FLAML 等探索依赖；它们是试过但最终未采用的外部算法。

## 2. 包内关键文件

- `corn_nitrogen_ai/`：原始特征、划分、聚合训练工具。
- `classmate/`：同学提供的 U-Net 相关代码。
- `outputs/splits/leaf_nitrogen_concentration_75_15_10/`：固定 5 折 group split。
- `outputs/group_aggregate_five_fold/.../group_features.csv`：旧算法 group 聚合特征缓存。
- `outputs/nitrogen_level_classifier/enhanced_optimization/enhanced_features.csv`：旧算法增强手工特征缓存。
- `outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features.csv`：当前采用的 U-Net mask 增强特征缓存。
- `outputs/classmate_unet_weights_continued_lr3e4_e8/best_unet.pt`：用于生成当前 U-Net 特征的权重。
- `outputs/nitrogen_level_classifier/u_algorithm_optimization_key_results.csv`：关键实验对比表。
- `outputs/nitrogen_level_classifier/ordinal_diagnostics/`：ordinal 诊断输出。

## 3. 一键复现

直接运行：

```powershell
.\reproduce_best_results.ps1
```

脚本会依次复现：

- 严格正式 U 特征结果：`58.89%`
- 固定融合 validation-auto 结果：`60.95%`
- 当前 low-to-medium soft override 结果：validation-auto `61.27%`，探索固定最好 `61.43%`
- ordinal 诊断表：within-1、QWK、边界距离、有效测试组数说明

输出位置：

- `outputs/nitrogen_level_classifier/reproduce_formal_u_feature_5889/run_summary.json`
- `outputs/nitrogen_level_classifier/reproduce_fixed_fusion_auto_6095/run_summary.json`
- `outputs/nitrogen_level_classifier/reproduce_lowmedium_soft_6143/run_summary.json`
- `outputs/nitrogen_level_classifier/ordinal_diagnostics/ORDINAL_DIAGNOSTICS.md`

## 4. 推荐汇报口径

最稳妥的正式口径：

> 在严格 validation-selected 口径下，U-Net mask 增强特征将三等级叶氮分类准确率从 `56.19%` 提升到 `58.89%`。

如果允许把“三策略多数融合 + 低到中 soft-score 保守改判”作为预定义最终算法，可以补充：

> 当前预定义固定融合算法在 5 折 pooled 测试结果上达到 `61.43%`，相比旧正式基线提升 `+5.24` 个百分点；其中 validation-auto 选择的同族规则为 `61.27%`。

注意事项：

- 5 折测试集是同一批 `126` 个 group 重复评估，不是 `630` 个独立样本。
- 因此 `58.89%`、`61.27%`、`61.43%` 的小差异不应被讲成统计显著突破。
- 当前最佳固定融合的 within-1 accuracy 为 `91.75%`，QWK 为 `0.478`；错误中约 `78.60%` 是相邻等级错误。
- 误分样本更贴近分位边界：错误样本到边界中位距离 `0.0550`，正确样本为 `0.1097`。

## 5. 关于回归再切档

我们已经按“连续叶氮回归 -> train 阈值切三档”的路线做过补充实验：

- validation-selected regression-to-cut：`52.54%`
- exploratory best observed regression-to-cut：`55.08%`

结论是：这个方向能让 within-1 很高，但 nominal accuracy 没有超过分类/融合路线，主要问题是 low/high 容易被压到 medium。因此目前更适合把它作为方法论对照，而不是替换最终模型。

