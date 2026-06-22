"""Build evidence that NUtE binary screening is supported by regression signal.

This script consumes existing corrected 6.11 outputs. It does not retrain
models; it checks whether continuous NUtE regression scores carry enough
directional signal to justify high/low screening.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[1]
REGRESSION_DIR = (
    ROOT
    / "outputs"
    / "target_probe"
    / "nute_611_v10_pl1_5fold_fast"
    / "view_v10__plant_1__feature_all"
)
SPLITS_DIR = ROOT / "outputs" / "splits" / "nute_6_11_75_15_10"
UNSEEN_DIR = ROOT / "outputs" / "target_probe" / "nute_611_unseen_variety_check"
BINARY_DIR = ROOT / "outputs" / "target_probe" / "binary_nute_611_v10_pl1_overfit_control"
OUT_DIR = ROOT / "outputs" / "target_probe" / "regression_supports_binary_screening_611"
FIG_DIR = OUT_DIR / "figures"
REPORT_FIG_DIR = ROOT / "reports" / "figures" / "regression_supports_binary_screening_611"


TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}
COLORS = {
    "blue": {"base": "#A3BEFA", "dark": "#2E4780", "light": "#CEDFFE"},
    "orange": {"base": "#F0986E", "dark": "#804126", "light": "#FFBDA1"},
    "olive": {"base": "#A3D576", "dark": "#386411", "light": "#BEEB96"},
    "gold": {"base": "#FFE15B", "dark": "#736422", "light": "#FFEA8F"},
    "pink": {"base": "#F390CA", "dark": "#8A3A6F", "light": "#F5BACC"},
    "neutral": {"base": "#C5CAD3", "dark": "#464C55", "light": "#E2E5EA"},
}


def read_csv(path: Path) -> pd.DataFrame:
    """Read CSVs written by earlier scripts, tolerating BOMs."""
    return pd.read_csv(path, encoding="utf-8-sig")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def use_chart_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": TOKENS["surface"],
            "figure.edgecolor": "none",
            "savefig.facecolor": TOKENS["surface"],
            "savefig.edgecolor": "none",
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["ink"],
            "axes.grid": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "font.family": "sans-serif",
            "font.sans-serif": ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
            "font.monospace": ["Consolas", "DejaVu Sans Mono", "monospace"],
            "patch.linewidth": 1.0,
        }
    )


def add_chart_header(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title("")
    fig.subplots_adjust(top=0.84)
    left = ax.get_position().x0
    fig.text(left, 0.965, title, ha="left", va="top", fontsize=13, fontweight="semibold", color=TOKENS["ink"])
    fig.text(left, 0.915, subtitle, ha="left", va="top", fontsize=9, color=TOKENS["muted"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def pearson(x: pd.Series, y: pd.Series) -> float:
    return float(pd.Series(x).corr(pd.Series(y), method="pearson"))


def spearman(x: pd.Series, y: pd.Series) -> float:
    return float(pd.Series(x).corr(pd.Series(y), method="spearman"))


def collect_regression_predictions(selected_model: str) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for fold in range(1, 6):
        path = REGRESSION_DIR / f"fold_{fold}" / "predictions.csv"
        pred = read_csv(path)
        pred = pred[pred["model"].astype(str).eq(selected_model)].copy()
        if pred.empty:
            raise ValueError(f"No predictions for model {selected_model!r} in {path}")
        pred["fold"] = fold
        pred["y_true"] = pd.to_numeric(pred["y_true"], errors="coerce")
        pred["y_pred"] = pd.to_numeric(pred["y_pred"], errors="coerce")
        pred = pred.dropna(subset=["y_true", "y_pred"])
        parts.append(pred)
    return pd.concat(parts, ignore_index=True)


def train_medians_by_fold() -> dict[int, float]:
    medians: dict[int, float] = {}
    for fold in range(1, 6):
        split = read_csv(SPLITS_DIR / f"fold_{fold}.csv")
        split = split[
            split["view"].astype(str).str.upper().eq("V10")
            & split["plant"].astype(str).eq("1")
            & split[f"fold_{fold}"].astype(str).eq("train")
        ].copy()
        train_groups = split[["group_plot_rep_n", "NUtE"]].drop_duplicates()
        medians[fold] = float(pd.to_numeric(train_groups["NUtE"], errors="coerce").quantile(0.50))
    return medians


def regression_binary_metrics(reg: pd.DataFrame) -> dict[str, float]:
    y_true = reg["true_high"].astype(int).to_numpy()
    y_pred = reg["reg_pred_high"].astype(int).to_numpy()
    score = reg["y_pred"].astype(float).to_numpy()
    return {
        "n": float(len(reg)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, score)),
        "pearson": pearson(reg["y_pred"], reg["y_true"]),
        "spearman": spearman(reg["y_pred"], reg["y_true"]),
    }


def summarize_distribution(df: pd.DataFrame, group_col: str, value_col: str) -> pd.DataFrame:
    records = []
    for key, sub in df.groupby(group_col, sort=True):
        values = pd.to_numeric(sub[value_col], errors="coerce").dropna()
        records.append(
            {
                group_col: key,
                "n": int(values.size),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "std": float(values.std(ddof=1)),
                "q25": float(values.quantile(0.25)),
                "q75": float(values.quantile(0.75)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(records)


def make_regression_scatter(reg: pd.DataFrame, metrics: dict[str, float]) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=150)
    ax.scatter(
        reg["y_pred"],
        reg["y_true"],
        s=24,
        color=COLORS["blue"]["base"],
        edgecolors=COLORS["blue"]["dark"],
        linewidths=0.5,
        alpha=0.68,
    )
    low = float(min(reg["y_pred"].min(), reg["y_true"].min()))
    high = float(max(reg["y_pred"].max(), reg["y_true"].max()))
    ax.plot([low, high], [low, high], color=COLORS["neutral"]["dark"], linestyle=":", linewidth=1.0)
    slope, intercept = np.polyfit(reg["y_pred"].astype(float), reg["y_true"].astype(float), deg=1)
    x_fit = np.linspace(low, high, 100)
    ax.plot(x_fit, slope * x_fit + intercept, color=COLORS["orange"]["dark"], linewidth=1.2)
    ax.set_xlabel("Predicted NUtE")
    ax.set_ylabel("True NUtE")
    ax.text(
        0.02,
        0.98,
        f"R2={metrics['r2']:.3f}\nPearson={metrics['pearson']:.3f}\nSpearman={metrics['spearman']:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=TOKENS["ink"],
        bbox={"boxstyle": "round,pad=0.35", "facecolor": TOKENS["panel"], "edgecolor": COLORS["neutral"]["base"]},
    )
    add_chart_header(
        fig,
        ax,
        "Regression predictions retain directional NUtE signal",
        "Corrected 6.11 V10/PL1 extra_trees test predictions across five folds",
    )
    out = FIG_DIR / "regression_true_vs_pred.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_binary_boxplot(binary: pd.DataFrame, dist: pd.DataFrame, selected_model: str) -> Path:
    plot_df = binary.copy()
    plot_df["Predicted class"] = np.where(plot_df["y_pred"].astype(int).eq(1), "Predicted high", "Predicted low")
    order = ["Predicted low", "Predicted high"]
    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=150)
    values = [plot_df.loc[plot_df["Predicted class"].eq(label), "y_value"].to_numpy(dtype=float) for label in order]
    bp = ax.boxplot(values, positions=[0, 1], widths=0.48, patch_artist=True, showfliers=False)
    fills = [COLORS["orange"]["light"], COLORS["olive"]["base"]]
    edges = [COLORS["orange"]["dark"], COLORS["olive"]["dark"]]
    for patch, fill, edge in zip(bp["boxes"], fills, edges):
        patch.set_facecolor(fill)
        patch.set_edgecolor(edge)
    for element in ["whiskers", "caps", "medians"]:
        for artist in bp[element]:
            artist.set_color(COLORS["neutral"]["dark"] if element != "medians" else TOKENS["ink"])
            artist.set_linewidth(1.0)
    rng = np.random.default_rng(20260615)
    for i, vals in enumerate(values):
        jitter = rng.normal(0, 0.055, size=len(vals))
        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=10,
            color=COLORS["neutral"]["dark"],
            alpha=0.22,
            linewidths=0,
        )
    means = dist.set_index("predicted_class")["mean"].to_dict()
    for idx, label in enumerate(order):
        key = 1 if label.endswith("high") else 0
        if key in means:
            ax.scatter(idx, means[key], color=COLORS["blue"]["dark"], s=45, zorder=5, label="Mean" if idx == 0 else None)
            ax.text(idx + 0.10, means[key], f"mean {means[key]:.1f}", va="center", fontsize=8, color=TOKENS["ink"])
    ax.set_xlabel("")
    ax.set_ylabel("True NUtE")
    ax.set_xticks([0, 1], order)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False)
    add_chart_header(
        fig,
        ax,
        "Predicted high plants have higher measured NUtE",
        f"Median-split binary classifier, model={selected_model}; boxes show true corrected 6.11 NUtE",
    )
    out = FIG_DIR / "binary_true_nute_by_predicted_class.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_confidence_bins(conf_bins: pd.DataFrame, selected_model: str) -> Path:
    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=150)
    plot_df = conf_bins.copy()
    plot_df["bin_label"] = plot_df["bin"].astype(str)
    x = np.arange(len(plot_df))
    ax.plot(
        x,
        plot_df["mean_true_nute"].to_numpy(dtype=float),
        marker="o",
        color=COLORS["olive"]["dark"],
        linewidth=1.2,
    )
    ax.fill_between(
        x,
        plot_df["q25_true_nute"].to_numpy(dtype=float),
        plot_df["q75_true_nute"].to_numpy(dtype=float),
        color=COLORS["olive"]["light"],
        alpha=0.35,
        linewidth=0,
    )
    for i, row in plot_df.reset_index(drop=True).iterrows():
        ax.text(i, row["mean_true_nute"] + 0.25, f"n={int(row['n'])}", ha="center", fontsize=8, color=TOKENS["muted"])
    ax.set_xlabel("Classifier high-score quantile")
    ax.set_ylabel("Mean true NUtE")
    ax.set_xticks(np.arange(len(plot_df)), plot_df["bin_label"], rotation=12, ha="right")
    add_chart_header(
        fig,
        ax,
        "Higher classifier high-score corresponds to higher true NUtE",
        f"Median-split binary classifier, model={selected_model}; shaded band is interquartile range",
    )
    out = FIG_DIR / "binary_high_score_bins_true_nute.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    use_chart_theme()

    selection = load_json(REGRESSION_DIR / "global_validation_selection.json")
    selected_reg_model = selection["best_by_validation"]["model"]
    reg = collect_regression_predictions(selected_reg_model)
    medians = train_medians_by_fold()
    reg["train_median"] = reg["fold"].map(medians)
    reg["true_high"] = (reg["y_true"] > reg["train_median"]).astype(int)
    reg["reg_pred_high"] = (reg["y_pred"] > reg["train_median"]).astype(int)

    reg_metrics = {
        "n": float(len(reg)),
        "mae": float(mean_absolute_error(reg["y_true"], reg["y_pred"])),
        "rmse": float(mean_squared_error(reg["y_true"], reg["y_pred"]) ** 0.5),
        "r2": float(r2_score(reg["y_true"], reg["y_pred"])),
        "pearson": pearson(reg["y_pred"], reg["y_true"]),
        "spearman": spearman(reg["y_pred"], reg["y_true"]),
    }
    reg_cut = regression_binary_metrics(reg)

    binary_selection = read_csv(BINARY_DIR / "overfit_penalized_selection.csv")
    median_selected = binary_selection[
        binary_selection["target"].astype(str).eq("NUtE")
        & binary_selection["mode"].astype(str).eq("median_all")
        & binary_selection["cohort"].astype(str).eq("all")
    ].iloc[0]
    selected_binary_model = str(median_selected["model"])

    binary_preds = read_csv(BINARY_DIR / "test_predictions.csv")
    binary = binary_preds[
        binary_preds["target"].astype(str).eq("NUtE")
        & binary_preds["mode"].astype(str).eq("median_all")
        & binary_preds["cohort"].astype(str).eq("all")
        & binary_preds["model"].astype(str).eq(selected_binary_model)
    ].copy()
    binary["y_value"] = pd.to_numeric(binary["y_value"], errors="coerce")
    binary["y_true"] = pd.to_numeric(binary["y_true"], errors="coerce").astype(int)
    binary["y_pred"] = pd.to_numeric(binary["y_pred"], errors="coerce").astype(int)
    binary["y_score"] = pd.to_numeric(binary["y_score"], errors="coerce")
    binary = binary.dropna(subset=["y_value", "y_score"])
    binary["predicted_class"] = binary["y_pred"].astype(int)

    binary_dist = summarize_distribution(binary, "predicted_class", "y_value")
    binary_dist["predicted_label"] = np.where(binary_dist["predicted_class"].eq(1), "Predicted high", "Predicted low")
    binary_dist["true_mean_gap_vs_low"] = (
        binary_dist["mean"] - binary_dist.loc[binary_dist["predicted_class"].eq(0), "mean"].iloc[0]
    )

    binary_test_metrics = {
        "n": float(len(binary)),
        "accuracy": float(accuracy_score(binary["y_true"], binary["y_pred"])),
        "balanced_accuracy": float(balanced_accuracy_score(binary["y_true"], binary["y_pred"])),
        "roc_auc": float(roc_auc_score(binary["y_true"], binary["y_score"])),
        "score_true_pearson": pearson(binary["y_score"], binary["y_value"]),
        "score_true_spearman": spearman(binary["y_score"], binary["y_value"]),
    }

    binary["score_bin"] = pd.qcut(binary["y_score"], q=5, duplicates="drop")
    conf_bins = (
        binary.groupby("score_bin", observed=True)
        .agg(
            n=("y_value", "size"),
            min_score=("y_score", "min"),
            max_score=("y_score", "max"),
            mean_score=("y_score", "mean"),
            mean_true_nute=("y_value", "mean"),
            median_true_nute=("y_value", "median"),
            q25_true_nute=("y_value", lambda s: s.quantile(0.25)),
            q75_true_nute=("y_value", lambda s: s.quantile(0.75)),
            true_high_rate=("y_true", "mean"),
        )
        .reset_index()
    )
    conf_bins["bin"] = [f"Q{i + 1}" for i in range(len(conf_bins))]
    conf_bins["score_bin"] = conf_bins["score_bin"].astype(str)

    unseen = load_json(UNSEEN_DIR / "metrics_summary.json")
    unseen_main = unseen["main_model_test_summary"]

    regression_scatter = make_regression_scatter(reg, reg_metrics)
    binary_boxplot = make_binary_boxplot(binary, binary_dist, selected_binary_model)
    confidence_plot = make_confidence_bins(conf_bins, selected_binary_model)
    for path in [regression_scatter, binary_boxplot, confidence_plot]:
        shutil.copy2(path, REPORT_FIG_DIR / path.name)

    reg_out = reg[
        [
            "sample_id",
            "image_path",
            "fold",
            "plot_id",
            "rep",
            "nitrogen",
            "view",
            "plant",
            "variety",
            "y_true",
            "y_pred",
            "train_median",
            "true_high",
            "reg_pred_high",
        ]
    ].copy()
    reg_out.to_csv(OUT_DIR / "regression_test_predictions_with_binary_cut.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([reg_metrics]).to_csv(OUT_DIR / "continuous_regression_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([reg_cut]).to_csv(OUT_DIR / "regression_score_cut_binary_metrics.csv", index=False, encoding="utf-8-sig")
    binary_dist.to_csv(OUT_DIR / "binary_predicted_class_true_nute_distribution.csv", index=False, encoding="utf-8-sig")
    conf_bins.to_csv(OUT_DIR / "binary_high_score_bins_true_nute.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([binary_test_metrics]).to_csv(OUT_DIR / "binary_classifier_support_metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "continuous_regression": {"model": selected_reg_model, **reg_metrics},
        "unseen_variety_regression": {
            "model": unseen_main["model"],
            "mae": unseen_main["mae_mean"],
            "rmse": unseen_main["rmse_mean"],
            "r2": unseen_main["r2_mean"],
            "pearson": unseen_main["pearson_mean"],
            "spearman": unseen_main["spearman_mean"],
            "max_leakage_overlap": unseen["max_leakage_overlap"],
        },
        "regression_score_cut_binary": reg_cut,
        "binary_classifier": {"model": selected_binary_model, **binary_test_metrics},
        "binary_true_nute_distribution_by_predicted_class": binary_dist.to_dict(orient="records"),
        "confidence_bins": conf_bins.to_dict(orient="records"),
        "figures": {
            "regression_true_vs_pred": str(regression_scatter.relative_to(ROOT)),
            "binary_true_nute_by_predicted_class": str(binary_boxplot.relative_to(ROOT)),
            "binary_high_score_bins_true_nute": str(confidence_plot.relative_to(ROOT)),
            "report_regression_true_vs_pred": str((REPORT_FIG_DIR / regression_scatter.name).relative_to(ROOT)),
            "report_binary_true_nute_by_predicted_class": str((REPORT_FIG_DIR / binary_boxplot.name).relative_to(ROOT)),
            "report_binary_high_score_bins_true_nute": str((REPORT_FIG_DIR / confidence_plot.name).relative_to(ROOT)),
        },
    }
    with (OUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    markdown_lines = [
        "# Regression Supports Binary NUtE Screening 6.11",
        "",
        f"- Continuous regression model: `{selected_reg_model}`",
        f"- Binary classifier model: `{selected_binary_model}`",
        f"- Regression MAE/RMSE/R2: {reg_metrics['mae']:.3f} / {reg_metrics['rmse']:.3f} / {reg_metrics['r2']:.3f}",
        f"- Regression Pearson/Spearman: {reg_metrics['pearson']:.3f} / {reg_metrics['spearman']:.3f}",
        f"- Regression score median-cut accuracy/balanced accuracy/AUC: {reg_cut['accuracy']:.3f} / {reg_cut['balanced_accuracy']:.3f} / {reg_cut['roc_auc']:.3f}",
        f"- Binary classifier accuracy/balanced accuracy/AUC: {binary_test_metrics['accuracy']:.3f} / {binary_test_metrics['balanced_accuracy']:.3f} / {binary_test_metrics['roc_auc']:.3f}",
        f"- Binary score vs true NUtE Pearson/Spearman: {binary_test_metrics['score_true_pearson']:.3f} / {binary_test_metrics['score_true_spearman']:.3f}",
        "",
    ]
    (OUT_DIR / "summary_for_markdown.md").write_text("\n".join(markdown_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
