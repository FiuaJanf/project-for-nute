"""Error analysis for corrected 6.11 NUtE high/low screening."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = (
    ROOT
    / "outputs/target_probe/binary_nute_611_v10_pl1_overfit_control"
    / "overfit_control_train_val_test_predictions.csv"
)
OUT_DIR = ROOT / "outputs/target_probe/error_analysis_nute_611"
FIG_DIR = OUT_DIR / "figures"


def summarize_bool_rate(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    return (
        frame.groupby(group_col, dropna=False)
        .agg(
            n=("is_correct", "size"),
            accuracy=("is_correct", "mean"),
            error_rate=("is_error", "mean"),
            mean_abs_distance=("abs_nute_distance_to_cut", "mean"),
            mean_confidence=("confidence", "mean"),
            true_high_rate=("y_true", "mean"),
            pred_high_rate=("y_pred", "mean"),
        )
        .reset_index()
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_PATH)
    pred = pred[
        pred["mode"].eq("median_all")
        & pred["model"].eq("select80_svm_linear_c0p1")
        & pred["split"].eq("test")
    ].copy()
    pred["is_correct"] = pred["y_true"].astype(int).eq(pred["y_pred"].astype(int))
    pred["is_error"] = ~pred["is_correct"]
    pred["confidence"] = (pred["y_score"].astype(float) - 0.5).abs()
    pred["nute_distance_to_cut"] = pred["NUtE"].astype(float) - pred["high_cut"].astype(float)
    pred["abs_nute_distance_to_cut"] = pred["nute_distance_to_cut"].abs()
    pred["true_label"] = np.where(pred["y_true"].eq(1), "true_high", "true_low")
    pred["pred_label"] = np.where(pred["y_pred"].eq(1), "pred_high", "pred_low")
    pred["error_type"] = np.select(
        [
            pred["y_true"].eq(1) & pred["y_pred"].eq(0),
            pred["y_true"].eq(0) & pred["y_pred"].eq(1),
        ],
        ["false_low", "false_high"],
        default="correct",
    )

    q = pred["abs_nute_distance_to_cut"].quantile([0, 0.25, 0.50, 0.75, 1.0]).to_numpy()
    q = np.unique(q)
    if len(q) >= 3:
        pred["distance_bin"] = pd.cut(
            pred["abs_nute_distance_to_cut"],
            bins=q,
            include_lowest=True,
            duplicates="drop",
        ).astype(str)
    else:
        pred["distance_bin"] = "all"

    overall = {
        "test_n": int(len(pred)),
        "accuracy": float(pred["is_correct"].mean()),
        "error_rate": float(pred["is_error"].mean()),
        "mean_abs_distance_correct": float(pred.loc[pred["is_correct"], "abs_nute_distance_to_cut"].mean()),
        "mean_abs_distance_error": float(pred.loc[pred["is_error"], "abs_nute_distance_to_cut"].mean()),
        "median_abs_distance_correct": float(pred.loc[pred["is_correct"], "abs_nute_distance_to_cut"].median()),
        "median_abs_distance_error": float(pred.loc[pred["is_error"], "abs_nute_distance_to_cut"].median()),
        "mean_confidence_correct": float(pred.loc[pred["is_correct"], "confidence"].mean()),
        "mean_confidence_error": float(pred.loc[pred["is_error"], "confidence"].mean()),
    }

    by_distance = summarize_bool_rate(pred, "distance_bin")
    by_nitrogen = summarize_bool_rate(pred, "nitrogen")
    by_error_type = (
        pred.groupby("error_type")
        .agg(
            n=("sample_id", "size"),
            mean_nute=("NUtE", "mean"),
            median_nute=("NUtE", "median"),
            mean_confidence=("confidence", "mean"),
            mean_abs_distance=("abs_nute_distance_to_cut", "mean"),
        )
        .reset_index()
    )
    by_variety = summarize_bool_rate(pred, "variety").sort_values(["n", "error_rate"], ascending=[False, False])
    confident_errors = pred[pred["is_error"]].sort_values("confidence", ascending=False).head(30)

    pred.to_csv(OUT_DIR / "fixed_split_test_predictions_with_error_flags.csv", index=False, encoding="utf-8-sig")
    by_distance.to_csv(OUT_DIR / "error_by_distance_to_threshold.csv", index=False, encoding="utf-8-sig")
    by_nitrogen.to_csv(OUT_DIR / "error_by_nitrogen.csv", index=False, encoding="utf-8-sig")
    by_error_type.to_csv(OUT_DIR / "error_by_error_type.csv", index=False, encoding="utf-8-sig")
    by_variety.to_csv(OUT_DIR / "error_by_variety.csv", index=False, encoding="utf-8-sig")
    confident_errors.to_csv(OUT_DIR / "top_confident_errors.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    x = np.arange(len(by_distance))
    ax.bar(x, by_distance["error_rate"], color="#E47B00", alpha=0.82)
    ax.set_xticks(x, by_distance["distance_bin"], rotation=18, ha="right")
    ax.set_ylabel("Error rate")
    ax.set_title("Errors by distance from train-median NUtE threshold", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_rate_by_threshold_distance.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    data = [
        pred.loc[pred["is_correct"], "abs_nute_distance_to_cut"].to_numpy(),
        pred.loc[pred["is_error"], "abs_nute_distance_to_cut"].to_numpy(),
    ]
    ax.boxplot(data, labels=["Correct", "Error"], patch_artist=True, boxprops={"facecolor": "#D8E7DF", "color": "#0B7A53"}, medianprops={"color": "#E47B00"})
    ax.set_ylabel("Absolute distance to NUtE threshold")
    ax.set_title("Error samples are closer to the NUtE high/low threshold", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "distance_to_threshold_correct_vs_error.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.bar(by_nitrogen["nitrogen"].astype(str), by_nitrogen["accuracy"], color="#0B7A53", alpha=0.82)
    ax.set_ylim(0.45, 0.85)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Nitrogen treatment")
    ax.set_title("Fixed-split test accuracy by nitrogen treatment", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "accuracy_by_nitrogen.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    colors = np.where(pred["is_correct"], "#0B7A53", "#E47B00")
    ax.scatter(pred["NUtE"], pred["y_score"], c=colors, alpha=0.72, s=24, edgecolors="none")
    ax.axvline(pred["high_cut"].median(), color="#23342E", lw=1.4, ls="--", label="median threshold")
    ax.axhline(0.5, color="#23342E", lw=1.0, ls=":")
    ax.set_xlabel("True NUtE")
    ax.set_ylabel("Predicted high-score")
    ax.set_title("Prediction score vs true NUtE on fixed test folds", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(color="#E5EEE9")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "score_vs_true_nute_correctness.png", dpi=220)
    plt.close(fig)

    payload = {
        "input_predictions": str(PRED_PATH.relative_to(ROOT)),
        "overall": overall,
        "error_by_nitrogen": by_nitrogen.to_dict(orient="records"),
        "error_by_distance": by_distance.to_dict(orient="records"),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Error Analysis for Corrected 6.11 NUtE High/Low Screening",
        "",
        "This analysis uses the fixed overfit-controlled `median_all` test predictions.",
        "",
        "## Overall",
        "",
        f"- Test N: `{overall['test_n']}`",
        f"- Accuracy: `{overall['accuracy']:.3f}`",
        f"- Mean absolute distance to threshold, correct samples: `{overall['mean_abs_distance_correct']:.3f}`",
        f"- Mean absolute distance to threshold, error samples: `{overall['mean_abs_distance_error']:.3f}`",
        f"- Mean confidence, correct samples: `{overall['mean_confidence_correct']:.3f}`",
        f"- Mean confidence, error samples: `{overall['mean_confidence_error']:.3f}`",
        "",
        "## By Nitrogen Treatment",
        "",
        "| Treatment | N | Accuracy | Error rate | Mean confidence |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in by_nitrogen.iterrows():
        lines.append(
            f"| {row['nitrogen']} | {int(row['n'])} | {row['accuracy']:.3f} | {row['error_rate']:.3f} | {row['mean_confidence']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If errors are concentrated near the NUtE threshold, this supports the high-confidence screening policy.",
            "- Confident errors should be inspected before claiming field-ready deployment; they are the risky cases for an operational demo.",
            "- Treatment-wise accuracy helps check whether the classifier is biased toward one nitrogen level.",
            "",
            "## Figures",
            "",
            "- `figures/error_rate_by_threshold_distance.png`",
            "- `figures/distance_to_threshold_correct_vs_error.png`",
            "- `figures/accuracy_by_nitrogen.png`",
            "- `figures/score_vs_true_nute_correctness.png`",
        ]
    )
    (OUT_DIR / "ERROR_ANALYSIS_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(overall, ensure_ascii=False, indent=2))
    print(by_nitrogen.to_string(index=False))
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
