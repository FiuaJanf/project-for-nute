# 项目说明

这个项目用于根据标准化玉米叶片图像预测叶片氮浓度。当前默认标签来自：

```text
表型数据最终版.xlsx
```

当前默认预测目标：

```text
Leaf nitrogen concentration
```

也就是叶片氮浓度。

## 一句话版本

项目流程是：读取图片和 Excel 表型数据，按 `plot_id + rep + nitrogen` 匹配标签，提取叶片颜色、纹理、形态和植被指数特征，用无数据泄露的 75% / 15% / 10% 五折划分训练模型，最后用网页 demo 上传单张玉米叶片图片预测氮浓度。

## 核心结果

当前推荐汇报的主模型是：

```text
R3 / PL1 / enhanced all features + hybrid_vote
```

严格固定测试集五折结果：

```text
MAE  = 0.170
RMSE = 0.224
R²   = 0.190
```

五折集成结果：

```text
MAE  = 0.169
RMSE = 0.222
R²   = 0.201
```

和早期模型相比：

| 版本 | RMSE | R² |
|---|---:|---:|
| 早期 all features | 0.228 | 0.159 |
| 增强特征 + tree_vote | 0.225 | 0.182 |
| 增强特征 + hybrid_vote | 0.224 | 0.190 |
| hybrid_vote 五折集成 | 0.222 | 0.201 |

## 代码入口

| 文件 | 作用 |
|---|---|
| `check_dataset.py` | 检查图像和 Excel 标签是否能匹配 |
| `run_baseline.py` | 跑单次传统机器学习模型 |
| `run_experiments.py` | 批量跑视角、植株、特征组合实验 |
| `make_splits.py` | 生成无泄漏 train / val / test 五折划分 |
| `run_split_folds.py` | 按固定五折划分训练和测试模型 |
| `analyze_predictions.py` | 残差分析和五折集成 |
| `run_group_aggregate_folds.py` | 多视角、多植株图像聚合实验 |
| `run_cnn.py` | CNN 图像回归 baseline |
| `train_final_model.py` | 训练最终 demo 模型 |
| `predict_image.py` | 用保存好的模型预测新图片 |
| `demo_app.py` | 本地网页上传图片预测 |
| `make_final_report.py` | 生成中文报告草稿 |

## 核心模块

| 模块 | 作用 |
|---|---|
| `corn_nitrogen_ai/metadata.py` | 扫描图片、解析文件名、匹配表型标签 |
| `corn_nitrogen_ai/features.py` | 生成叶片 mask，提取图像特征 |
| `corn_nitrogen_ai/splits.py` | 生成防数据泄露的数据划分 |
| `corn_nitrogen_ai/train_ml.py` | 传统机器学习训练主逻辑 |
| `corn_nitrogen_ai/run_split_folds.py` | 五折训练和评估 |
| `corn_nitrogen_ai/analyze_predictions.py` | 预测结果、残差和集成分析 |
| `corn_nitrogen_ai/train_group_aggregate.py` | 多图聚合建模 |
| `corn_nitrogen_ai/train_cnn.py` | CNN baseline |
| `corn_nitrogen_ai/predict.py` | 单张或多张图片预测 |

## 数据划分原则

最重要的是避免数据泄露。项目使用：

```text
group_col = group_plot_rep_n
```

这个字段等于：

```text
plot_id + rep + nitrogen
```

也就是说，同一个生物学样本下的所有图片只能同时出现在 train、val、test 中的一个集合里，不能一部分进入训练集、一部分进入测试集。

当前划分比例：

```text
train = 75%
val   = 15%
test  = 10%
```

并且 test 集是固定的，五折只改变 train / val 的划分。

## 主要命令

检查数据：

```powershell
python -B check_dataset.py
```

生成五折划分：

```powershell
python -B make_splits.py --n-folds 5 --train-ratio 0.75 --val-ratio 0.15 --test-ratio 0.10 --group-col group_plot_rep_n --test-mode fixed --output-dir outputs/splits/leaf_nitrogen_concentration_75_15_10
```

运行当前主模型五折验证：

```powershell
python -B run_split_folds.py --splits-dir outputs/splits/leaf_nitrogen_concentration_75_15_10 --view R3 --plant 1 --feature-set all --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote
```

做五折集成和残差分析：

```powershell
python -B analyze_predictions.py --fold-root outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/view_r3__plant_1__feature_all --output-dir outputs/analysis/leaf_nitrogen_r3_pl1_hybrid_vote_ensemble
```

训练最终 demo 模型：

```powershell
python -B train_final_model.py --view R3 --plant 1 --feature-set all --model-name hybrid_vote --features-csv outputs/five_fold_75_15_10_leaf_nitrogen_concentration_enhanced_vote/_feature_cache/features__view_r3__plant_1__seed_42.csv --fast --output-dir outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote
```

启动本地中文 demo：

```powershell
python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser
```

浏览器打开：

```text
http://127.0.0.1:8765
```

## 中文 Demo 模型

当前网页 demo 默认加载：

```text
outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote/model_bundle.joblib
```

这个模型是在全部 R3 / PL1 样本上训练出来的最终演示模型。它适合做网页演示；正式准确度仍然要引用五折固定测试集结果。

## 怎么给组员解释

可以这样说：

> 我们不是简单随机划分图片，而是按同一个 plot、重复和氮处理作为一个生物学分组进行划分，避免同一株或同一处理样本的不同图片同时出现在训练集和测试集。模型主要利用叶片颜色、黄化比例、纹理和植被指数来预测叶片氮浓度。当前最好的单张图片模型是 hybrid_vote，固定测试集五折 RMSE 为 0.224，R² 为 0.190；五折集成后 RMSE 为 0.222，R² 为 0.201。

## 当前局限

1. R² 仍然不高，说明模型能捕捉趋势，但还不能替代实验室化学检测。
2. 高氮 HN 样本仍有低估倾向，极端值会被模型拉向中间。
3. CNN 目前表现弱于手工特征模型，可能是样本量还不够大。
4. 如果未来能拿到真实骨架、轮廓或更多田间环境图像，可以继续提升模型泛化能力。
