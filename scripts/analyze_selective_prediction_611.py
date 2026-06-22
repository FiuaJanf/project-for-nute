"""Selective prediction analysis for corrected 6.11 NUtE high/low screening.

This analysis does not train a new model. It uses the overfit-controlled
median_all classifier predictions, chooses confidence cutoffs on validation
folds, and evaluates only the selected high-confidence test samples.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = (
    ROOT
    / "outputs/target_probe/binary_nute_611_v10_pl1_overfit_control"
    / "overfit_control_train_val_test_predictions.csv"
)
OUT_DIR = ROOT / "outputs/target_probe/selective_prediction_nute_611"
FIG_DIR = OUT_DIR / "figures"
COVERAGES = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]


def safe_auc(y_true: pd.Series, y_score: pd.Series) -> float:
    if len(pd.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_precision(frame: pd.DataFrame, pred_label: int) -> float:
    sub = frame[frame["y_pred"].eq(pred_label)]
    if sub.empty:
        return float("nan")
    if pred_label == 1:
        return float(sub["y_true"].eq(1).mean())
    return float(sub["y_true"].eq(0).mean())


def metric_row(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "selected_n": 0,
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "auc": float("nan"),
            "pred_high_precision": float("nan"),
            "pred_low_precision": float("nan"),
            "selected_true_high_rate": float("nan"),
            "mean_true_nute": float("nan"),
        }
    return {
        "selected_n": int(len(frame)),
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "balanced_accuracy": float(balanced_accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)),
        "auc": safe_auc(frame["y_true"], frame["y_score"]),
        "pred_high_precision": safe_precision(frame, 1),
        "pred_low_precision": safe_precision(frame, 0),
        "selected_true_high_rate": float(frame["y_true"].eq(1).mean()),
        "mean_true_nute": float(frame["NUtE"].mean()),
    }


def confidence(score: pd.Series) -> pd.Series:
    score = pd.to_numeric(score, errors="coerce")
    return (score - 0.5).abs()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    pred = pd.read_csv(PRED_PATH)
    pred = pred[pred["mode"].eq("median_all") & pred["model"].eq("select80_svm_linear_c0p1")].copy()
    pred["confidence"] = confidence(pred["y_score"])
    pred = pred.dropna(subset=["confidence", "y_true", "y_pred", "y_score", "NUtE"])

    rows: list[dict[str, object]] = []
    selected_parts: list[pd.DataFrame] = []
    for coverage in COVERAGES:
        for fold, fold_df in pred.groupby("fold"):
            val = fold_df[fold_df["split"].eq("val")].copy()
            test = fold_df[fold_df["split"].eq("test")].copy()
            if val.empty or test.empty:
                continue
            if coverage >= 1.0:
                cutoff = -np.inf
            else:
                cutoff = float(val["confidence"].quantile(1.0 - coverage))
            selected = test[test["confidence"].ge(cutoff)].copy()
            selected["target_coverage"] = coverage
            selected["confidence_cutoff_from_val"] = cutoff
            selected_parts.append(selected)
            row = {
                "fold": int(fold),
                "target_coverage": coverage,
                "confidence_cutoff_from_val": cutoff,
                "test_n": int(len(test)),
                "actual_coverage": float(len(selected) / len(test)) if len(test) else float("nan"),
                **metric_row(selected),
            }
            rows.append(row)

    by_fold = pd.DataFrame(rows)
    selected_df = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    by_fold.to_csv(OUT_DIR / "selective_prediction_by_fold.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(OUT_DIR / "selective_prediction_selected_test_samples.csv", index=False, encoding="utf-8-sig")

    pooled_records: list[dict[str, object]] = []
    for coverage, sub in selected_df.groupby("target_coverage"):
        total_test_n = int(pred[pred["split"].eq("test")]["sample_id"].count())
        pooled_records.append(
            {
                "target_coverage": float(coverage),
                "actual_coverage": float(len(sub) / total_test_n) if total_test_n else float("nan"),
                "test_n_total": total_test_n,
                **metric_row(sub),
                "mean_fold_accuracy": float(by_fold[by_fold["target_coverage"].eq(coverage)]["accuracy"].mean()),
                "std_fold_accuracy": float(by_fold[by_fold["target_coverage"].eq(coverage)]["accuracy"].std(ddof=1)),
            }
        )
    pooled = pd.DataFrame(pooled_records).sort_values("target_coverage")
    pooled.to_csv(OUT_DIR / "selective_prediction_summary.csv", index=False, encoding="utf-8-sig")

    # Baseline full-test row from the same predictions.
    full_test = pred[pred["split"].eq("test")].copy()
    full_metrics = metric_row(full_test)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    x = pooled["actual_coverage"] * 100
    ax.plot(x, pooled["accuracy"], marker="o", lw=2.4, label="Accuracy", color="#0B7A53")
    ax.plot(x, pooled["balanced_accuracy"], marker="o", lw=2.0, label="Balanced accuracy", color="#2D6A9F")
    ax.axhline(full_metrics["accuracy"], color="#0B7A53", ls="--", lw=1.4, alpha=0.6, label="Full-test accuracy")
    ax.set_xlabel("Actual test coverage (%)")
    ax.set_ylabel("Metric")
    ax.set_ylim(0.58, max(0.82, float(pooled[["accuracy", "balanced_accuracy"]].max().max()) + 0.04))
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("NUtE selective prediction: high-confidence subset vs coverage", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "selective_accuracy_vs_coverage.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    ax.plot(x, pooled["pred_high_precision"], marker="o", lw=2.4, label="Precision among predicted high", color="#0B7A53")
    ax.plot(x, pooled["pred_low_precision"], marker="o", lw=2.4, label="Precision among predicted low", color="#E47B00")
    ax.set_xlabel("Actual test coverage (%)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.50, 0.90)
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("NUtE selective prediction: high/low precision by coverage", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "selective_precision_vs_coverage.png", dpi=220)
    plt.close(fig)

    summary = {
        "input_predictions": str(PRED_PATH.relative_to(ROOT)),
        "model": "select80_svm_linear_c0p1",
        "mode": "median_all",
        "thresholding": "confidence cutoff is chosen on validation split per fold, then applied to test split",
        "full_test_metrics": full_metrics,
        "best_accuracy_row": pooled.sort_values(["accuracy", "actual_coverage"], ascending=[False, True]).iloc[0].to_dict(),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# NUtE Selective Prediction / High-Confidence Screening (6.11 corrected)",
        "",
        "This analysis keeps the overfit-controlled `median_all` model fixed and changes only the decision policy.",
        "For each fold, the confidence cutoff is chosen on the validation split and then applied to the test split.",
        "",
        "## Main Result",
        "",
        "| Target coverage | Actual coverage | Selected N | Accuracy | Balanced Acc | AUC | Pred-high precision | Pred-low precision |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in pooled.iterrows():
        lines.append(
            "| {target_coverage:.0%} | {actual_coverage:.1%} | {selected_n:.0f} | {accuracy:.3f} | {balanced_accuracy:.3f} | {auc:.3f} | {pred_high_precision:.3f} | {pred_low_precision:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Full-test accuracy from the same fixed model is `{full_metrics['accuracy']:.3f}`.",
            "- Selective prediction is useful only if high-confidence subsets improve reliability enough to justify leaving uncertain samples uncalled.",
            "- This is aligned with a breeding-screening workflow: prioritize confident high/low candidates for follow-up measurement.",
            "",
            "## Figures",
            "",
            "- `figures/selective_accuracy_vs_coverage.png`",
            "- `figures/selective_precision_vs_coverage.png`",
        ]
    )
    (OUT_DIR / "SELECTIVE_PREDICTION_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(pooled.to_string(index=False))
    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()
