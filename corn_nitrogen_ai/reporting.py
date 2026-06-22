"""Generate lightweight report figures from experiment summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument(
        "--view-summary",
        default="outputs/experiments/leaf_nitrogen_concentration/summary.csv",
    )
    parser.add_argument(
        "--variety-summary",
        default="outputs/experiments_variety_split/leaf_nitrogen_concentration/summary.csv",
    )
    parser.add_argument(
        "--ablation-summary",
        default="outputs/experiments_ablation/leaf_nitrogen_concentration/summary.csv",
    )
    parser.add_argument(
        "--hybrid-aggregate",
        default=(
            "outputs/five_fold_75_15_10_leaf_nitrogen_concentration_hybrid_vote/"
            "view_r3__plant_1__feature_all/five_fold_aggregate.csv"
        ),
    )
    parser.add_argument(
        "--hybrid-analysis",
        default="outputs/analysis/leaf_nitrogen_r3_pl1_hybrid_vote_ensemble/analysis_summary.json",
    )
    parser.add_argument("--cnn-root", default="outputs/cnn")
    return parser


def _read_summary(path: str | Path) -> pd.DataFrame | None:
    path = Path(path)
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "rmse" in df.columns:
        df["rmse"] = pd.to_numeric(df["rmse"], errors="coerce")
    if "r2" in df.columns:
        df["r2"] = pd.to_numeric(df["r2"], errors="coerce")
    if "mae" in df.columns:
        df["mae"] = pd.to_numeric(df["mae"], errors="coerce")
    return df


def _plot_metric_bar(
    df: pd.DataFrame,
    label_col: str,
    metric: str,
    title: str,
    output_path: Path,
) -> None:
    plot_df = df.dropna(subset=[metric]).sort_values(metric, ascending=(metric != "r2"))
    labels = plot_df[label_col].astype(str).tolist()
    values = plot_df[metric].astype(float).tolist()

    width = max(7, min(14, 0.75 * len(labels) + 3))
    plt.figure(figsize=(width, 4.5))
    bars = plt.bar(labels, values, color="#2f6f73")
    plt.title(title)
    plt.ylabel(metric.upper())
    plt.xticks(rotation=35, ha="right")
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def _add_label_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if {"view", "plant"}.issubset(df.columns):
        df["view_plant"] = (
            df["view"].astype(str).str.upper() + " / PL" + df["plant"].astype(str)
        )
    if {"feature_set"}.issubset(df.columns):
        df["feature_label"] = df["feature_set"].astype(str)
    return df


def _read_cnn_summaries(root: str | Path) -> pd.DataFrame | None:
    root = Path(root)
    if not root.exists():
        return None
    rows = []
    for path in sorted(root.rglob("run_summary.json")):
        with open(path, "r", encoding="utf-8") as f:
            row = json.load(f)
        row["output_dir"] = str(path.parent)
        row["experiment"] = path.parent.name
        row["rmse"] = row.get("best_test_rmse")
        row["mae"] = row.get("best_test_mae")
        row["r2"] = row.get("best_test_r2")
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows)
    if "target_column" in df.columns:
        df = df[df["target_column"].astype(str).str.lower() == "leaf nitrogen concentration"]
    if df.empty:
        return None
    for col in ["rmse", "mae", "r2"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _markdown_table(df: pd.DataFrame, cols: list[str], max_rows: int = 12) -> str:
    visible = df[cols].head(max_rows).copy()
    for col in ["mae", "rmse", "r2"]:
        if col in visible.columns:
            visible[col] = pd.to_numeric(visible[col], errors="coerce").map(lambda x: f"{x:.3f}")
    rows = [[str(col) for col in visible.columns]]
    rows.extend([[str(value) for value in row] for row in visible.to_numpy().tolist()])
    widths = [max(len(row[idx]) for row in rows) for idx in range(len(rows[0]))]
    header = "| " + " | ".join(rows[0][idx].ljust(widths[idx]) for idx in range(len(widths))) + " |"
    sep = "| " + " | ".join("-" * widths[idx] for idx in range(len(widths))) + " |"
    body = [
        "| " + " | ".join(row[idx].ljust(widths[idx]) for idx in range(len(widths))) + " |"
        for row in rows[1:]
    ]
    return "\n".join([header, sep, *body])


def run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sections: list[str] = ["# Auto-Generated Experiment Report\n"]

    hybrid_agg = _read_summary(args.hybrid_aggregate)
    hybrid_analysis_path = Path(args.hybrid_analysis)
    hybrid_analysis = None
    if hybrid_analysis_path.exists():
        with open(hybrid_analysis_path, "r", encoding="utf-8") as f:
            hybrid_analysis = json.load(f)
    if hybrid_agg is not None:
        sections.append("## Current Hybrid Single-Image Result\n")
        sections.append(_markdown_table(hybrid_agg, ["stat", "mae", "rmse", "r2"], max_rows=2))
        if hybrid_analysis is not None:
            overall = hybrid_analysis.get("overall", {})
            sections.append(
                "\nFive-fold ensemble: "
                f"MAE {overall.get('mae', float('nan')):.3f}, "
                f"RMSE {overall.get('rmse', float('nan')):.3f}, "
                f"R2 {overall.get('r2', float('nan')):.3f}\n"
            )
        sections.append("\n")

    view_df = _read_summary(args.view_summary)
    if view_df is not None:
        view_df = _add_label_columns(view_df)
        _plot_metric_bar(
            view_df,
            "view_plant",
            "rmse",
            "View/Plant Comparison by RMSE",
            output_dir / "view_plant_rmse.png",
        )
        _plot_metric_bar(
            view_df,
            "view_plant",
            "r2",
            "View/Plant Comparison by R2",
            output_dir / "view_plant_r2.png",
        )
        ranked = view_df.sort_values("rmse")
        sections.append("## View/Plant Comparison\n")
        sections.append(_markdown_table(ranked, ["view", "plant", "model", "mae", "rmse", "r2"]))
        sections.append("\n")

    variety_df = _read_summary(args.variety_summary)
    if variety_df is not None:
        variety_df = _add_label_columns(variety_df)
        _plot_metric_bar(
            variety_df,
            "view_plant",
            "rmse",
            "Unseen-Variety Split by RMSE",
            output_dir / "variety_split_rmse.png",
        )
        ranked = variety_df.sort_values("rmse")
        sections.append("## Unseen-Variety Split\n")
        sections.append(_markdown_table(ranked, ["view", "plant", "model", "mae", "rmse", "r2"]))
        sections.append("\n")

    ablation_df = _read_summary(args.ablation_summary)
    if ablation_df is not None:
        ablation_df = _add_label_columns(ablation_df)
        _plot_metric_bar(
            ablation_df,
            "feature_label",
            "rmse",
            "Feature Ablation by RMSE",
            output_dir / "feature_ablation_rmse.png",
        )
        _plot_metric_bar(
            ablation_df,
            "feature_label",
            "r2",
            "Feature Ablation by R2",
            output_dir / "feature_ablation_r2.png",
        )
        ranked = ablation_df.sort_values("rmse")
        sections.append("## Feature Ablation\n")
        sections.append(
            _markdown_table(
                ranked,
                ["feature_set", "feature_count", "model", "mae", "rmse", "r2"],
            )
        )
        sections.append("\n")

    cnn_df = _read_cnn_summaries(args.cnn_root)
    if cnn_df is not None:
        _plot_metric_bar(
            cnn_df,
            "experiment",
            "rmse",
            "CNN Experiments by RMSE",
            output_dir / "cnn_rmse.png",
        )
        ranked = cnn_df.sort_values("rmse")
        sections.append("## CNN Baselines\n")
        sections.append(
            _markdown_table(
                ranked,
                ["experiment", "model", "image_mode", "image_size", "best_epoch", "mae", "rmse", "r2"],
            )
        )
        sections.append("\n")

    report_path = output_dir / "auto_summary.md"
    report_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Saved report: {report_path}")


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
