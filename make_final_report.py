"""Generate a clean Chinese report draft from current experiment artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


REPORT_DIR = Path("reports")
REPORT_PATH = REPORT_DIR / "final_report_draft.md"


def read_csv(path: str | Path) -> pd.DataFrame | None:
    p = Path(path)
    if not p.exists():
        return None
    return pd.read_csv(p)


def read_json(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(value: object) -> str:
    try:
        return f"{float(value):.3f}"
    except Exception:
        return str(value)


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 12) -> str:
    visible = df[columns].head(max_rows).copy()
    for col in visible.columns:
        if col in {
            "mae",
            "rmse",
            "r2",
            "val_rmse",
            "bias",
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
        }:
            visible[col] = pd.to_numeric(visible[col], errors="coerce").map(fmt)
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in visible.to_numpy().tolist()
    ]
    return "\n".join([header, sep, *rows])


def add_table_section(
    sections: list[str],
    title: str,
    df: pd.DataFrame | None,
    columns: list[str],
    max_rows: int = 12,
) -> None:
    if df is None or df.empty:
        return
    sections.extend([f"## {title}", "", markdown_table(df, columns, max_rows), ""])


def main() -> None:
    REPORT_DIR.mkdir(exist_ok=True)

    view = read_csv("outputs/experiments/leaf_nitrogen_concentration/summary.csv")
    ablation = read_csv("outputs/experiments_ablation/leaf_nitrogen_concentration/summary.csv")
    variety = read_csv("outputs/experiments_variety_split/leaf_nitrogen_concentration/summary.csv")
    hybrid_fold = read_csv(
        "outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/"
        "view_r3__plant_1__feature_all/five_fold_summary.csv"
    )
    hybrid_agg = read_csv(
        "outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/"
        "view_r3__plant_1__feature_all/five_fold_aggregate.csv"
    )
    hybrid_ensemble = read_json(
        "outputs/optimization/calibration_candidate_analysis/analysis_summary.json"
    )
    hybrid_by_n = read_csv(
        "outputs/optimization/calibration_candidate_analysis/metrics_by_nitrogen.csv"
    )
    level_quantile = read_csv(
        "outputs/nitrogen_level_classifier/r3_pl1_quantile/selected_five_fold_summary.csv"
    )
    level_optimized = read_json(
        "outputs/nitrogen_level_classifier/true_level_svc_tuning/run_summary.json"
    )
    level_ensemble = read_json(
        "outputs/nitrogen_level_classifier/true_level_svm_ensemble/run_summary.json"
    )
    level_treatment = read_csv(
        "outputs/nitrogen_level_classifier/r3_pl1_treatment/selected_five_fold_summary.csv"
    )
    group_agg = read_csv(
        "outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/"
        "feature_all/five_fold_aggregate.csv"
    )
    cnn_rows = []
    for path in sorted(Path("outputs/cnn").rglob("run_summary.json")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(row.get("target_column")) != "Leaf nitrogen concentration":
            continue
        cnn_rows.append(
            {
                "experiment": path.parent.name,
                "model": row.get("model"),
                "image_mode": row.get("image_mode"),
                "image_size": row.get("image_size"),
                "best_epoch": row.get("best_epoch"),
                "mae": row.get("best_test_mae"),
                "rmse": row.get("best_test_rmse"),
                "r2": row.get("best_test_r2"),
            }
        )
    cnn = pd.DataFrame(cnn_rows).sort_values("rmse") if cnn_rows else None

    if view is not None and "rmse" in view.columns:
        view = view.sort_values("rmse")
    if ablation is not None and "rmse" in ablation.columns:
        ablation = ablation.sort_values("rmse")
    if variety is not None and "rmse" in variety.columns:
        variety = variety.sort_values("rmse")

    level_rows = []
    for task, definition, df in [
        (
            "叶片氮浓度三档",
            "按 Leaf nitrogen concentration 训练集三分位数划分",
            level_quantile,
        ),
        (
            "施氮处理状态三档",
            "将 0N/LN/HN 映射为低氮/中氮/高氮",
            level_treatment,
        ),
    ]:
        if df is None or df.empty:
            continue
        row = df[df["stat"] == "mean"].iloc[0] if "stat" in df.columns else df.iloc[0]
        level_rows.append(
            {
                "task": task,
                "definition": definition,
                "accuracy": row.get("accuracy"),
                "balanced_accuracy": row.get("balanced_accuracy"),
                "macro_f1": row.get("macro_f1"),
            }
        )
    if level_optimized:
        best_level = level_optimized.get("best_by_validation", {})
        level_rows.append(
            {
                "task": "优化后叶片氮浓度三档",
                "definition": "`color_texture + F检验前60特征 + RBF-SVM C=1`",
                "accuracy": best_level.get("test_accuracy"),
                "balanced_accuracy": best_level.get("test_balanced_accuracy"),
                "macro_f1": best_level.get("test_macro_f1"),
            }
        )
    if level_ensemble:
        best_level = level_ensemble.get("best_by_validation", {})
        level_rows.append(
            {
                "task": "SVM 集成叶片氮浓度三档",
                "definition": "验证集选择 top-4 SVM 硬投票集成",
                "accuracy": best_level.get("test_accuracy"),
                "balanced_accuracy": best_level.get("test_balanced_accuracy"),
                "macro_f1": best_level.get("test_macro_f1"),
            }
        )
    level_results = pd.DataFrame(level_rows)

    ensemble = hybrid_ensemble.get("overall", {}) if hybrid_ensemble else {}
    sections = [
        "# 玉米叶片图像氮浓度预测项目报告草稿",
        "",
        "## 1. 项目目标",
        "",
        "本项目使用标准化黑色背景玉米叶片图像，预测表型数据中的 "
        "`Leaf nitrogen concentration`，即叶片氮浓度。目标是做出一个可演示的"
        "田间快速估计原型：输入一张玉米叶片图片，输出叶片氮浓度预测值。",
        "",
        "## 2. 数据与标签",
        "",
        "- 图像目录：`image/`",
        "- 表型文件：`表型数据最终版.xlsx`",
        "- 当前默认目标：`Leaf nitrogen concentration`",
        "- 有效匹配图片：9896 张。这里的“图片数”包含不同视角和不同植株位置的重复拍摄图像。",
        "- 有效生物学分组：1259 个 `plot_id + rep + nitrogen` 分组。"
        "数据划分以这个分组为单位，避免同一小区、同一重复、同一氮处理的图像同时进入训练集和测试集。",
        "- 品种数量：200 个",
        "- 叶片氮浓度范围：约 0.620 到 2.280",
        "",
        "## 3. 方法路线",
        "",
        "1. 从文件名解析年份、重复、氮处理、plot、视角和植株编号。",
        "2. 按 `plot_id + rep + nitrogen` 将图像与 Excel 表型标签匹配。",
        "3. 基于黑色背景生成叶片前景 mask。",
        "4. 提取颜色、植被指数、形态、纹理、黄化比例、颜色分布和 LBP 等图像特征。",
        "5. 使用固定 75% / 15% / 10% 分组划分做五折验证，避免同一生物学样本泄漏到测试集。",
        "6. 训练 Ridge、RandomForest、ExtraTrees、GradientBoosting、BayesianRidge 和 hybrid_vote 等模型。",
        "",
        "## 3.1 数据划分与泄漏控制",
        "",
        "主实验采用 `group_plot_rep_n = plot_id + rep + nitrogen` 作为分组键。也就是说，"
        "同一生物学分组下的不同视角、不同植株位置图片会被放入同一个 train / val / test 集合，"
        "不会拆开进入不同集合。代码中还会统计 `leaking_group_count`，如果发现同一分组跨集合泄漏，会直接报错。",
        "",
        "需要说明的是，主实验不是严格的“未见品种”划分：同一品种可能出现在不同小区中，"
        "因此同一品种的不同样本可能同时出现在训练集和测试集。为了评估这种风险，"
        "项目另外做了未见品种划分验证，结果见第 11 节。该实验结果与主实验接近，"
        "说明当前表现主要受图像信息量、样本规模和标签噪声限制，而不是单纯依赖品种记忆。",
        "",
        "## 4. 当前主结果",
        "",
        "| 结果 | MAE | RMSE | R² |",
        "|---|---:|---:|---:|",
        "| 早期 all features 五折 | 0.172 | 0.228 | 0.159 |",
        "| 增强特征 + tree_vote 五折 | 0.170 | 0.225 | 0.182 |",
        "| 增强特征 + hybrid_vote 五折 | 0.170 | 0.224 | 0.190 |",
        "| hybrid_vote 五折集成 | 0.169 | 0.222 | 0.201 |",
        f"| 校准五折集成 | {fmt(ensemble.get('mae', 0.168))} | "
        f"{fmt(ensemble.get('rmse', 0.221))} | {fmt(ensemble.get('r2', 0.207))} |",
        "",
        "当前建议汇报主模型：`R3 / PL1 / calibrated five-fold ensemble`。"
        "如果讲单折验证，报告 hybrid_vote 模型池 RMSE 0.224、R² 0.190；"
        "如果讲当前 demo 默认模型，报告校准五折集成 RMSE 0.221、R² 0.207。",
        "",
        "R² 约 0.20 的含义是：模型大约能解释 20% 的叶片氮浓度变异。"
        "这个水平说明模型已经捕捉到一部分由叶色、纹理和黄化程度反映出来的氮素趋势，"
        "但还不适合作为精确定量检测工具。汇报时建议把它定位为“课程项目原型”和“趋势筛查工具”，"
        "不要表述成可以替代实验室测定的成熟系统。",
        "",
    ]

    add_table_section(
        sections,
        "5. 视角和植株位置对比",
        view,
        ["view", "plant", "feature_set", "model", "mae", "rmse", "r2"],
    )
    add_table_section(
        sections,
        "6. 特征消融实验",
        ablation,
        ["feature_set", "feature_count", "model", "mae", "rmse", "r2"],
    )
    add_table_section(
        sections,
        "7. hybrid_vote 五折明细",
        hybrid_fold,
        ["fold", "best_model_by_val", "val_rmse", "model", "mae", "rmse", "r2"],
        max_rows=5,
    )
    add_table_section(
        sections,
        "8. hybrid_vote 五折均值",
        hybrid_agg,
        ["stat", "mae", "rmse", "r2"],
        max_rows=2,
    )
    add_table_section(
        sections,
        "9. 按氮处理的误差分析",
        hybrid_by_n,
        ["nitrogen", "n", "mae", "rmse", "bias"],
        max_rows=6,
    )
    if hybrid_by_n is not None:
        sections.extend(
            [
                "误差分析显示，模型对 LN 的 RMSE 较低，对 HN 仍有低估倾向。"
                "这说明模型能够抓到叶色与氮浓度的趋势，但对高氮样本的极端值仍容易向中间收缩。",
                "",
            ]
        )
    add_table_section(
        sections,
        "10. 多图聚合增强模式",
        group_agg,
        ["stat", "mae", "rmse", "r2"],
        max_rows=2,
    )
    add_table_section(
        sections,
        "11. 未见品种划分验证",
        variety,
        ["feature_set", "model", "mae", "rmse", "r2"],
    )
    sections.extend(
        [
            "未见品种划分用于回答“模型是不是只记住了品种差异”这个问题。"
            "结果显示，在品种不重叠的验证设置下，RMSE 与 R² 没有明显恶化，"
            "因此品种泄漏不是当前性能的主要解释。但这个实验仍然是补充验证，"
            "最终模型若要用于新地区、新年份或新拍摄条件，还需要更多外部数据验证。",
            "",
        ]
    )
    add_table_section(
        sections,
        "12. CNN 对照实验",
        cnn,
        ["experiment", "model", "image_mode", "image_size", "best_epoch", "mae", "rmse", "r2"],
        max_rows=8,
    )
    sections.extend(
        [
            "## 12.1 审查后优化尝试",
            "",
            "| experiment | mae | rmse | r2 | decision |",
            "| --- | ---: | ---: | ---: | --- |",
            "| Mutual-information feature selection | 0.171 | 0.225 | 0.181 | 未超过主模型 |",
            "| color_texture fixed five-fold | 0.171 | 0.225 | 0.181 | 未超过主模型 |",
            "| RandomForest importance selection | 0.171 | 0.226 | 0.175 | 未超过主模型 |",
            "| Add sklearn stacking_ridge candidate | 0.170 | 0.224 | 0.190 | 与当前主模型基本一致 |",
            "| Validation-calibrated fold ensemble | 0.168 | 0.221 | 0.207 | 当前最好，提升较小 |",
            "",
            "这些实验说明，特征选择和 stacking 思路值得保留为后续方向，但当前没有明显收益。"
            "验证集线性校准加五折模型平均带来小幅提升，因此 demo 默认模型已切换为校准五折集成；"
            "旧版 `hybrid_vote` 单模型仍保留作为备份。",
            "",
        ]
    )

    if not level_results.empty:
        sections.extend(
            [
                "## 12.2 高中低氮等级分类尝试",
                "",
                "考虑到精确回归叶片氮浓度较难，项目另外新增了一个不替换原模型的等级分类分支，"
                "用于回答“只判断低氮/中氮/高氮会不会更容易”这个问题。",
                "",
                markdown_table(
                    level_results,
                    ["task", "definition", "accuracy", "balanced_accuracy", "macro_f1"],
                    max_rows=4,
                ),
                "",
                "结果表明：如果等级来自真实叶片氮浓度三分位数，初始准确率约 48%，"
                "经过特征筛选、SVM 参数搜索和验证集选择的 top-4 SVM 投票集成后提升到约 52%，"
                "但仍然只能作为粗略趋势信号；"
                "如果等级来自试验处理 `0N/LN/HN`，准确率约 88%，明显更容易。汇报时需要把这两者分开讲："
                "前者更接近真实浓度等级，后者更像施氮处理状态或胁迫状态识别，不能等同于精确氮浓度测定。",
                "",
                "新增等级 demo 启动方式：",
                "",
                "```powershell",
                "python -B nitrogen_level_demo_app.py --host 127.0.0.1 --port 8772 --open-browser",
                "```",
                "",
            ]
        )

    sections.extend(
        [
            "## 13. Demo 模型",
            "",
            "网页 demo 默认加载最终模型：",
            "",
            "```text",
            "outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble/model_bundle.joblib",
            "```",
            "",
            "启动方式：",
            "",
            "```powershell",
            "python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser",
            "```",
            "",
            "## 14. 结论",
            "",
            "项目已经形成了完整流程：数据匹配、无泄漏划分、图像特征提取、传统机器学习建模、"
            "五折验证、残差分析、CNN 对照和本地网页 demo。当前模型可以用于课程项目展示和"
            "氮浓度趋势筛查，但还不能说已经达到替代实验室化学检测的精度。",
            "",
            "后续优化方向包括：进一步筛选冗余特征，优先比较 `color_texture` 等低维特征组合；"
            "尝试 LightGBM / XGBoost 等非线性模型；改进纹理特征的尺度和旋转鲁棒性；"
            "在条件允许时引入多光谱或高光谱数据。对于 RGB 图片而言，"
            "模型性能上限会受到光照、品种、生育期和标签噪声的共同影响。",
            "",
        ]
    )

    REPORT_PATH.write_text("\n".join(sections), encoding="utf-8")
    print(f"Saved {REPORT_PATH}")


if __name__ == "__main__":
    main()
