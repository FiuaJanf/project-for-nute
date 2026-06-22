# 玉米叶片图像氮浓度预测项目报告草稿

## 1. 项目目标

本项目使用标准化黑色背景玉米叶片图像，预测表型数据中的 `Leaf nitrogen concentration`，即叶片氮浓度。目标是做出一个可演示的田间快速估计原型：输入一张玉米叶片图片，输出叶片氮浓度预测值。

## 2. 数据与标签

- 图像目录：`image/`
- 表型文件：`表型数据最终版.xlsx`
- 当前默认目标：`Leaf nitrogen concentration`
- 有效匹配图片：9896 张。这里的“图片数”包含不同视角和不同植株位置的重复拍摄图像。
- 有效生物学分组：1259 个 `plot_id + rep + nitrogen` 分组。数据划分以这个分组为单位，避免同一小区、同一重复、同一氮处理的图像同时进入训练集和测试集。
- 品种数量：200 个
- 叶片氮浓度范围：约 0.620 到 2.280

## 3. 方法路线

1. 从文件名解析年份、重复、氮处理、plot、视角和植株编号。
2. 按 `plot_id + rep + nitrogen` 将图像与 Excel 表型标签匹配。
3. 基于黑色背景生成叶片前景 mask。
4. 提取颜色、植被指数、形态、纹理、黄化比例、颜色分布和 LBP 等图像特征。
5. 使用固定 75% / 15% / 10% 分组划分做五折验证，避免同一生物学样本泄漏到测试集。
6. 训练 Ridge、RandomForest、ExtraTrees、GradientBoosting、BayesianRidge 和 hybrid_vote 等模型。

## 3.1 数据划分与泄漏控制

主实验采用 `group_plot_rep_n = plot_id + rep + nitrogen` 作为分组键。也就是说，同一生物学分组下的不同视角、不同植株位置图片会被放入同一个 train / val / test 集合，不会拆开进入不同集合。代码中还会统计 `leaking_group_count`，如果发现同一分组跨集合泄漏，会直接报错。

需要说明的是，主实验不是严格的“未见品种”划分：同一品种可能出现在不同小区中，因此同一品种的不同样本可能同时出现在训练集和测试集。为了评估这种风险，项目另外做了未见品种划分验证，结果见第 11 节。该实验结果与主实验接近，说明当前表现主要受图像信息量、样本规模和标签噪声限制，而不是单纯依赖品种记忆。

## 4. 当前主结果

| 结果 | MAE | RMSE | R² |
|---|---:|---:|---:|
| 早期 all features 五折 | 0.172 | 0.228 | 0.159 |
| 增强特征 + tree_vote 五折 | 0.170 | 0.225 | 0.182 |
| 增强特征 + hybrid_vote 五折 | 0.170 | 0.224 | 0.190 |
| hybrid_vote 五折集成 | 0.169 | 0.222 | 0.201 |
| 校准五折集成 | 0.168 | 0.221 | 0.207 |

当前建议汇报主模型：`R3 / PL1 / calibrated five-fold ensemble`。如果讲单折验证，报告 hybrid_vote 模型池 RMSE 0.224、R² 0.190；如果讲当前 demo 默认模型，报告校准五折集成 RMSE 0.221、R² 0.207。

R² 约 0.20 的含义是：模型大约能解释 20% 的叶片氮浓度变异。这个水平说明模型已经捕捉到一部分由叶色、纹理和黄化程度反映出来的氮素趋势，但还不适合作为精确定量检测工具。汇报时建议把它定位为“课程项目原型”和“趋势筛查工具”，不要表述成可以替代实验室测定的成熟系统。

## 5. 视角和植株位置对比

| view | plant | feature_set | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| r3 | 1 | all | ridge | 0.186 | 0.232 | 0.205 |
| r3 | 2 | all | ridge | 0.193 | 0.240 | 0.129 |
| r1 | 2 | all | ridge | 0.193 | 0.241 | 0.142 |
| v10 | 1 | all | ridge | 0.202 | 0.243 | 0.088 |
| v10 | 2 | all | extra_trees | 0.199 | 0.249 | 0.046 |
| r1 | 1 | all | ridge | 0.200 | 0.251 | 0.096 |
| v5 | 1 | all | random_forest | 0.214 | 0.260 | 0.026 |
| v5 | 2 | all | ridge | 0.218 | 0.276 | 0.010 |

## 6. 特征消融实验

| feature_set | feature_count | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- |
| color_texture | 56 | ridge | 0.180 | 0.224 | 0.258 |
| color_shape | 55 | ridge | 0.181 | 0.226 | 0.243 |
| color | 45 | ridge | 0.183 | 0.229 | 0.222 |
| vegetation | 40 | ridge | 0.184 | 0.231 | 0.214 |
| all | 106 | ridge | 0.186 | 0.232 | 0.205 |
| color_vegetation | 85 | ridge | 0.184 | 0.234 | 0.191 |
| texture | 11 | ridge | 0.198 | 0.249 | 0.083 |
| shape | 10 | ridge | 0.207 | 0.258 | 0.014 |

## 7. hybrid_vote 五折明细

| fold | best_model_by_val | val_rmse | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | extra_trees | 0.229 | extra_trees | 0.171 | 0.223 | 0.197 |
| 2 | gradient_boosting | 0.263 | gradient_boosting | 0.170 | 0.223 | 0.198 |
| 3 | random_forest | 0.232 | random_forest | 0.172 | 0.228 | 0.157 |
| 4 | hybrid_vote | 0.249 | hybrid_vote | 0.167 | 0.223 | 0.195 |
| 5 | hybrid_vote | 0.230 | hybrid_vote | 0.168 | 0.222 | 0.202 |

## 8. hybrid_vote 五折均值

| stat | mae | rmse | r2 |
| --- | --- | --- | --- |
| mean | 0.170 | 0.224 | 0.190 |
| std | 0.002 | 0.003 | 0.018 |

## 9. 按氮处理的误差分析

| nitrogen | n | mae | rmse | bias |
| --- | --- | --- | --- | --- |
| LN | 38 | 0.141 | 0.193 | 0.058 |
| 0N | 33 | 0.176 | 0.219 | 0.033 |
| HN | 55 | 0.182 | 0.240 | -0.054 |

误差分析显示，模型对 LN 的 RMSE 较低，对 HN 仍有低估倾向。这说明模型能够抓到叶色与氮浓度的趋势，但对高氮样本的极端值仍容易向中间收缩。

## 10. 多图聚合增强模式

| stat | mae | rmse | r2 |
| --- | --- | --- | --- |
| mean | 0.175 | 0.225 | 0.182 |
| std | 0.002 | 0.002 | 0.017 |

## 11. 未见品种划分验证

| feature_set | model | mae | rmse | r2 |
| --- | --- | --- | --- | --- |
| color_texture | ridge | 0.188 | 0.235 | 0.235 |
| all | ridge | 0.190 | 0.237 | 0.222 |

未见品种划分用于回答“模型是不是只记住了品种差异”这个问题。结果显示，在品种不重叠的验证设置下，RMSE 与 R² 没有明显恶化，因此品种泄漏不是当前性能的主要解释。但这个实验仍然是补充验证，最终模型若要用于新地区、新年份或新拍摄条件，还需要更多外部数据验证。

## 12. CNN 对照实验

| experiment | model | image_mode | image_size | best_epoch | mae | rmse | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| leaf_nitrogen_r3_pl1_tiny_fold1_raw_img128_lr1e4 | tiny_cnn | raw | 128 | 9 | 0.183 | 0.238 | 0.085 |
| leaf_nitrogen_r3_pl1_tiny_fold1_crop_img96_lr1e4 | tiny_cnn | crop | 96 | 4 | 0.186 | 0.241 | 0.063 |
| leaf_nitrogen_r3_pl1_tiny_fold1_img96_lr1e4 | tiny_cnn | raw | 96 | 6 | 0.186 | 0.241 | 0.060 |
| leaf_nitrogen_r3_pl1_tiny_fold1_masked_img96_lr1e4 | tiny_cnn | masked | 96 | 6 | 0.188 | 0.243 | 0.043 |

## 12.1 审查后优化尝试

| experiment | mae | rmse | r2 | decision |
| --- | ---: | ---: | ---: | --- |
| Mutual-information feature selection | 0.171 | 0.225 | 0.181 | 未超过主模型 |
| color_texture fixed five-fold | 0.171 | 0.225 | 0.181 | 未超过主模型 |
| RandomForest importance selection | 0.171 | 0.226 | 0.175 | 未超过主模型 |
| Add sklearn stacking_ridge candidate | 0.170 | 0.224 | 0.190 | 与当前主模型基本一致 |
| Validation-calibrated fold ensemble | 0.168 | 0.221 | 0.207 | 当前最好，提升较小 |

这些实验说明，特征选择和 stacking 思路值得保留为后续方向，但当前没有明显收益。验证集线性校准加五折模型平均带来小幅提升，因此 demo 默认模型已切换为校准五折集成；旧版 `hybrid_vote` 单模型仍保留作为备份。

## 12.2 高中低氮等级分类尝试

考虑到精确回归叶片氮浓度较难，项目另外新增了一个不替换原模型的等级分类分支，用于回答“只判断低氮/中氮/高氮会不会更容易”这个问题。

| task | definition | accuracy | balanced_accuracy | macro_f1 |
| --- | --- | --- | --- | --- |
| 叶片氮浓度三档 | 按 Leaf nitrogen concentration 训练集三分位数划分 | 0.483 | 0.482 | 0.477 |
| 优化后叶片氮浓度三档 | `color_texture + F检验前60特征 + RBF-SVM C=1` | 0.511 | 0.508 | 0.502 |
| SVM 集成叶片氮浓度三档 | 验证集选择 top-4 SVM 硬投票集成 | 0.521 | 0.516 | 0.513 |
| 施氮处理状态三档 | 将 0N/LN/HN 映射为低氮/中氮/高氮 | 0.884 | 0.880 | 0.883 |

结果表明：如果等级来自真实叶片氮浓度三分位数，初始准确率约 48%，经过特征筛选、SVM 参数搜索和验证集选择的 top-4 SVM 投票集成后提升到约 52%，但仍然只能作为粗略趋势信号；如果等级来自试验处理 `0N/LN/HN`，准确率约 88%，明显更容易。汇报时需要把这两者分开讲：前者更接近真实浓度等级，后者更像施氮处理状态或胁迫状态识别，不能等同于精确氮浓度测定。

新增等级 demo 启动方式：

```powershell
python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser
```

## 13. Demo 模型

网页 demo 默认加载最终模型：

```text
outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib
```

启动方式：

```powershell
python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser
```

## 14. 结论

项目已经形成了完整流程：数据匹配、无泄漏划分、图像特征提取、传统机器学习建模、五折验证、残差分析、CNN 对照和本地网页 demo。当前模型可以用于课程项目展示和氮浓度趋势筛查，但还不能说已经达到替代实验室化学检测的精度。

后续优化方向包括：进一步筛选冗余特征，优先比较 `color_texture` 等低维特征组合；尝试 LightGBM / XGBoost 等非线性模型；改进纹理特征的尺度和旋转鲁棒性；在条件允许时引入多光谱或高光谱数据。对于 RGB 图片而言，模型性能上限会受到光照、品种、生育期和标签噪声的共同影响。
