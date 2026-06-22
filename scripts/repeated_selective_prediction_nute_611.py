"""Repeated group split + selective prediction for corrected 6.11 NUtE.

This is an evidence-chain experiment, not a model search.  It keeps the current
overfit-controlled high/low classifier fixed and asks whether high-confidence
screening remains useful when the leakage-free group split is resampled.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from evaluate_binary_efficiency_classification import make_candidates, score_from_estimator
from repeated_group_split_nute_611 import (
    DEFAULT_FEATURES,
    DEFAULT_METADATA,
    labels_from_train_median,
    read_data,
    split_groups,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs/target_probe/repeated_selective_prediction_nute_611"
COVERAGES = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--metadata-csv", default=str(DEFAULT_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=611)
    parser.add_argument("--model", default="select80_svm_linear_c0p1")
    return parser


def confidence(score: pd.Series | np.ndarray) -> pd.Series:
    score = pd.Series(score, dtype=float)
    return (score - 0.5).abs()


def safe_auc(frame: pd.DataFrame) -> float:
    if frame.empty or frame["y_true"].nunique() < 2:
        return float("nan")
    return float(roc_auc_score(frame["y_true"], frame["y_score"]))


def safe_precision(frame: pd.DataFrame, pred_label: int) -> float:
    sub = frame[frame["y_pred"].eq(pred_label)]
    if sub.empty:
        return float("nan")
    if pred_label == 1:
        return float(sub["y_true"].eq(1).mean())
    return float(sub["y_true"].eq(0).mean())


def metrics_for(frame: pd.DataFrame) -> dict[str, float]:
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
        "auc": safe_auc(frame),
        "pred_high_precision": safe_precision(frame, 1),
        "pred_low_precision": safe_precision(frame, 0),
        "selected_true_high_rate": float(frame["y_true"].eq(1).mean()),
        "mean_true_nute": float(frame["NUtE"].mean()),
    }


def summarize(values: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {"mean": math.nan, "std": math.nan, "median": math.nan, "q10": math.nan, "q90": math.nan}
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "median": float(values.median()),
        "q10": float(values.quantile(0.10)),
        "q90": float(values.quantile(0.90)),
    }


def make_prediction_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: object,
    mask: pd.Series,
    y_all: pd.Series,
    split_name: str,
    repeat: int,
    threshold: float,
) -> pd.DataFrame:
    cols = [
        "sample_id",
        "image_path",
        "plot_id",
        "rep",
        "nitrogen",
        "view",
        "plant",
        "variety",
        "group_plot_rep_n",
        "NUtE",
    ]
    part = df.loc[mask, [col for col in cols if col in df.columns]].copy()
    part["repeat"] = repeat
    part["split"] = split_name
    part["threshold"] = threshold
    part["y_true"] = y_all.loc[mask].to_numpy()
    part["y_pred"] = np.asarray(model.predict(df.loc[mask, feature_cols]), dtype=int)
    part["y_score"] = score_from_estimator(model, df.loc[mask, feature_cols])
    part["confidence"] = confidence(part["y_score"]).to_numpy()
    return part


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = read_data(Path(args.features_csv), Path(args.metadata_csv))
    groups = df[["group_plot_rep_n", "NUtE"]].drop_duplicates("group_plot_rep_n").copy()
    estimator = make_candidates(args.seed)[args.model]

    selection_rows: list[dict[str, object]] = []
    selected_parts: list[pd.DataFrame] = []
    prediction_parts: list[pd.DataFrame] = []
    leakage_rows: list[dict[str, object]] = []

    for repeat in range(1, args.n_repeats + 1):
        split = split_groups(groups, repeat=repeat, seed=args.seed)
        y_all, threshold = labels_from_train_median(df, split["train"])

        train_mask = df["group_plot_rep_n"].astype(str).isin(split["train"])
        val_mask = df["group_plot_rep_n"].astype(str).isin(split["val"])
        test_mask = df["group_plot_rep_n"].astype(str).isin(split["test"])

        model = clone(estimator)
        model.fit(df.loc[train_mask, feature_cols], y_all[train_mask])

        leak_train_val = len(split["train"] & split["val"])
        leak_train_test = len(split["train"] & split["test"])
        leak_val_test = len(split["val"] & split["test"])
        leakage_rows.append(
            {
                "repeat": repeat,
                "train_val_overlap": leak_train_val,
                "train_test_overlap": leak_train_test,
                "val_test_overlap": leak_val_test,
                "leaking_group_count": leak_train_val + leak_train_test + leak_val_test,
                "train_median_threshold": threshold,
            }
        )

        val = make_prediction_frame(df, feature_cols, model, val_mask, y_all, "val", repeat, threshold)
        test = make_prediction_frame(df, feature_cols, model, test_mask, y_all, "test", repeat, threshold)
        prediction_parts.extend([val, test])

        for coverage in COVERAGES:
            cutoff = -np.inf if coverage >= 1.0 else float(val["confidence"].quantile(1.0 - coverage))
            selected = test[test["confidence"].ge(cutoff)].copy()
            selected["target_coverage"] = coverage
            selected["confidence_cutoff_from_val"] = cutoff
            selected_parts.append(selected)
            selection_rows.append(
                {
                    "repeat": repeat,
                    "target_coverage": coverage,
                    "confidence_cutoff_from_val": cutoff,
                    "test_n": int(len(test)),
                    "actual_coverage": float(len(selected) / len(test)) if len(test) else float("nan"),
                    **metrics_for(selected),
                }
            )
        print(f"repeat {repeat:02d}/{args.n_repeats} done")

    by_repeat = pd.DataFrame(selection_rows)
    selected_df = pd.concat(selected_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    leakage = pd.DataFrame(leakage_rows)

    by_repeat.to_csv(out_dir / "repeated_selective_by_repeat.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(out_dir / "repeated_selective_selected_test_samples.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "repeated_selective_val_test_predictions.csv", index=False, encoding="utf-8-sig")
    leakage.to_csv(out_dir / "repeated_selective_leakage_check.csv", index=False, encoding="utf-8-sig")

    summary_records: list[dict[str, object]] = []
    for coverage, sub in by_repeat.groupby("target_coverage"):
        row: dict[str, object] = {
            "target_coverage": float(coverage),
            "actual_coverage_mean": float(sub["actual_coverage"].mean()),
            "selected_n_mean": float(sub["selected_n"].mean()),
        }
        for metric in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "auc",
            "pred_high_precision",
            "pred_low_precision",
        ]:
            stats = summarize(sub[metric])
            for key, value in stats.items():
                row[f"{metric}_{key}"] = value
        summary_records.append(row)
    summary = pd.DataFrame(summary_records).sort_values("target_coverage")
    summary.to_csv(out_dir / "repeated_selective_summary.csv", index=False, encoding="utf-8-sig")

    x = summary["actual_coverage_mean"] * 100
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.errorbar(
        x,
        summary["accuracy_mean"],
        yerr=summary["accuracy_std"],
        marker="o",
        lw=2.3,
        capsize=3,
        color="#0B7A53",
        label="Accuracy mean +/- sd",
    )
    ax.plot(x, summary["balanced_accuracy_mean"], marker="o", lw=1.8, color="#2D6A9F", label="Balanced accuracy mean")
    ax.set_xlabel("Mean selected test coverage (%)")
    ax.set_ylabel("Metric")
    ax.set_ylim(0.55, max(0.84, float(summary["accuracy_mean"].max()) + 0.08))
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("Repeated group split selective prediction", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "repeated_selective_accuracy_by_coverage.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.errorbar(
        x,
        summary["pred_high_precision_mean"],
        yerr=summary["pred_high_precision_std"],
        marker="o",
        lw=2.1,
        capsize=3,
        color="#0B7A53",
        label="Predicted high precision",
    )
    ax.errorbar(
        x,
        summary["pred_low_precision_mean"],
        yerr=summary["pred_low_precision_std"],
        marker="o",
        lw=2.1,
        capsize=3,
        color="#E47B00",
        label="Predicted low precision",
    )
    ax.set_xlabel("Mean selected test coverage (%)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.50, 0.90)
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("Repeated selective prediction high/low precision", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "repeated_selective_precision_by_coverage.png", dpi=220)
    plt.close(fig)

    leakage_total = int(leakage["leaking_group_count"].sum())
    payload = {
        "task": "NUtE median high/low repeated group split selective prediction",
        "model": args.model,
        "n_repeats": args.n_repeats,
        "feature_count": len(feature_cols),
        "total_leaking_group_count": leakage_total,
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Repeated Selective Prediction for NUtE High/Low Screening",
        "",
        "This experiment combines repeated leakage-free group splits with validation-calibrated high-confidence screening.",
        "The model family is fixed; the purpose is to test whether high-confidence screening is stable rather than split-specific.",
        "",
        f"- Repeats: `{args.n_repeats}`",
        f"- Model: `{args.model}`",
        f"- Total leaking group count: `{leakage_total}`",
        "",
        "## Summary",
        "",
        "| Target coverage | Actual coverage | Acc mean | Acc std | Acc Q10 | Acc Q90 | AUC mean | Pred-high precision | Pred-low precision |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "| {target_coverage:.0%} | {actual_coverage_mean:.1%} | {accuracy_mean:.3f} | {accuracy_std:.3f} | {accuracy_q10:.3f} | {accuracy_q90:.3f} | {auc_mean:.3f} | {pred_high_precision_mean:.3f} | {pred_low_precision_mean:.3f} |".format(
                **row.to_dict()
            )
        )
    best = summary.sort_values(["accuracy_mean", "actual_coverage_mean"], ascending=[False, True]).iloc[0]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Best mean accuracy occurs around `{best['actual_coverage_mean']:.1%}` coverage with mean accuracy `{best['accuracy_mean']:.3f}`.",
            "- If the 40%-60% coverage rows stay above the full-coverage row, the demo can present high-confidence screening as a practical triage mode.",
            "- This supports a cautious workflow: confident high/low materials are prioritized, while uncertain samples remain for laboratory confirmation.",
            "",
            "## Figures",
            "",
            "- `figures/repeated_selective_accuracy_by_coverage.png`",
            "- `figures/repeated_selective_precision_by_coverage.png`",
        ]
    )
    (out_dir / "REPEATED_SELECTIVE_PREDICTION_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"Total leaking group count: {leakage_total}")
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
