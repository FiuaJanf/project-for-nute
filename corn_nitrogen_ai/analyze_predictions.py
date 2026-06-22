"""Analyze residuals and optional fold-ensemble predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold-root",
        default="outputs/five_fold_75_15_10_leaf_nitrogen_concentration/view_r3__plant_1__feature_all",
        help="Directory containing fold_N folders and five_fold_summary.csv.",
    )
    parser.add_argument("--output-dir", default="outputs/analysis/leaf_nitrogen_r3_pl1_all_ensemble")
    parser.add_argument("--top-n", type=int, default=20)
    return parser


def regression_metrics(df: pd.DataFrame) -> dict[str, float]:
    y_true = df["y_true"].astype(float).to_numpy()
    y_pred = df["y_pred"].astype(float).to_numpy()
    r2 = float(r2_score(y_true, y_pred)) if len(df) >= 2 else float("nan")
    return {
        "n": int(len(df)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "r2": r2,
        "bias": float(np.mean(y_pred - y_true)),
    }


def collect_selected_fold_predictions(fold_root: Path) -> pd.DataFrame:
    summary_path = fold_root / "five_fold_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing five-fold summary: {summary_path}")
    summary = pd.read_csv(summary_path)
    rows = []
    for _, row in summary.iterrows():
        fold = int(row["fold"])
        selected_model = str(row["best_model_by_val"])
        pred_path = fold_root / f"fold_{fold}" / "predictions.csv"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing predictions: {pred_path}")
        pred = pd.read_csv(pred_path)
        pred = pred[pred["model"].astype(str) == selected_model].copy()
        pred["fold"] = fold
        pred["selected_model"] = selected_model
        rows.append(pred)
    if not rows:
        raise ValueError(f"No selected model predictions found in {fold_root}")
    return pd.concat(rows, ignore_index=True)


def make_ensemble(df: pd.DataFrame) -> pd.DataFrame:
    id_cols = [
        col
        for col in ["image_path", "sample_id", "plot_id", "rep", "nitrogen", "view", "plant", "variety"]
        if col in df.columns
    ]
    ensemble = (
        df.groupby(id_cols, dropna=False)
        .agg(
            y_true=("y_true", "first"),
            y_pred=("y_pred", "mean"),
            pred_std=("y_pred", "std"),
            n_models=("y_pred", "size"),
            selected_models=("selected_model", lambda x: ",".join(sorted(set(map(str, x))))),
        )
        .reset_index()
    )
    ensemble["pred_std"] = ensemble["pred_std"].fillna(0.0)
    ensemble["residual"] = ensemble["y_pred"] - ensemble["y_true"]
    ensemble["abs_error"] = ensemble["residual"].abs()
    return ensemble


def group_metrics(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    if group_col not in df.columns:
        return pd.DataFrame()
    rows = []
    for value, group in df.groupby(group_col, dropna=False):
        row = {group_col: value, **regression_metrics(group)}
        rows.append(row)
    return pd.DataFrame(rows).sort_values("rmse")


def plot_residual_by_nitrogen(metrics: pd.DataFrame, output_path: Path) -> None:
    if metrics.empty or "nitrogen" not in metrics.columns:
        return
    plot_df = metrics.sort_values("nitrogen")
    x = np.arange(len(plot_df))
    plt.figure(figsize=(6.5, 4))
    plt.bar(x - 0.18, plot_df["rmse"], width=0.36, label="RMSE", color="#2f6f73")
    plt.bar(x + 0.18, plot_df["mae"], width=0.36, label="MAE", color="#8a6f2f")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xticks(x, plot_df["nitrogen"].astype(str))
    plt.ylabel("Error")
    plt.title("Ensemble Error by Nitrogen Treatment")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_residual_scatter(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6, 4.5))
    colors = {"0N": "#bf5b17", "LN": "#2f6f73", "HN": "#386cb0"}
    for nitrogen, group in df.groupby("nitrogen"):
        plt.scatter(
            group["y_true"],
            group["residual"],
            s=22,
            alpha=0.75,
            label=str(nitrogen),
            color=colors.get(str(nitrogen), None),
        )
    plt.axhline(0, color="black", linewidth=1)
    plt.xlabel("Measured leaf nitrogen concentration")
    plt.ylabel("Prediction residual")
    plt.title("Residuals by Measured Value")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def run(args: argparse.Namespace) -> dict[str, object]:
    fold_root = Path(args.fold_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = collect_selected_fold_predictions(fold_root)
    selected.to_csv(output_dir / "selected_fold_predictions.csv", index=False, encoding="utf-8-sig")
    ensemble = make_ensemble(selected)
    ensemble.to_csv(output_dir / "ensemble_predictions.csv", index=False, encoding="utf-8-sig")

    overall = regression_metrics(ensemble)
    nitrogen_metrics = group_metrics(ensemble, "nitrogen")
    variety_metrics = group_metrics(ensemble, "variety")
    worst_samples = ensemble.sort_values("abs_error", ascending=False).head(args.top_n)
    worst_varieties = variety_metrics.sort_values("rmse", ascending=False).head(args.top_n)

    nitrogen_metrics.to_csv(output_dir / "metrics_by_nitrogen.csv", index=False, encoding="utf-8-sig")
    variety_metrics.to_csv(output_dir / "metrics_by_variety.csv", index=False, encoding="utf-8-sig")
    worst_samples.to_csv(output_dir / "worst_samples.csv", index=False, encoding="utf-8-sig")
    worst_varieties.to_csv(output_dir / "worst_varieties.csv", index=False, encoding="utf-8-sig")

    plot_residual_by_nitrogen(nitrogen_metrics, output_dir / "error_by_nitrogen.png")
    plot_residual_scatter(ensemble, output_dir / "residual_scatter.png")

    summary = {
        "fold_root": str(fold_root),
        "output_dir": str(output_dir),
        "overall": overall,
        "nitrogen_metrics_csv": str(output_dir / "metrics_by_nitrogen.csv"),
        "worst_samples_csv": str(output_dir / "worst_samples.csv"),
    }
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
