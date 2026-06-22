"""Unseen-variety NUtE high/low and selective screening check.

The existing unseen-variety experiment is continuous regression.  This companion
script evaluates the current high/low screening storyline under the same strict
variety-held-out setting: test varieties never appear in train or validation.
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
from nute_unseen_variety_check import (
    DEFAULT_FEATURES,
    DEFAULT_METADATA,
    assign_roles,
    leakage_summary,
    load_dataset,
    make_variety_split,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs/target_probe/unseen_variety_binary_selective_nute_611"
COVERAGES = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--metadata-csv", default=str(DEFAULT_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--test-variety-ratio", type=float, default=0.20)
    parser.add_argument("--val-variety-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260614)
    parser.add_argument("--model", default="select80_svm_linear_c0p1")
    return parser


def confidence(score: pd.Series | np.ndarray) -> pd.Series:
    score = pd.Series(score, dtype=float)
    return (score - 0.5).abs()


def train_group_median(train_df: pd.DataFrame, target: str) -> float:
    groups = train_df[["group_plot_rep_n", target]].drop_duplicates("group_plot_rep_n")
    return float(groups[target].astype(float).quantile(0.50))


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
            "n": 0,
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "auc": float("nan"),
            "pred_high_precision": float("nan"),
            "pred_low_precision": float("nan"),
            "positive_rate": float("nan"),
            "score_true_pearson": float("nan"),
            "score_true_spearman": float("nan"),
        }
    return {
        "n": int(len(frame)),
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "balanced_accuracy": float(balanced_accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)),
        "auc": safe_auc(frame),
        "pred_high_precision": safe_precision(frame, 1),
        "pred_low_precision": safe_precision(frame, 0),
        "positive_rate": float(frame["y_true"].mean()),
        "score_true_pearson": float(frame["y_score"].corr(frame["NUtE"], method="pearson")),
        "score_true_spearman": float(frame["y_score"].corr(frame["NUtE"], method="spearman")),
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


def prediction_frame(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: object,
    indices: np.ndarray,
    split_name: str,
    repeat: int,
    threshold: float,
    target: str,
) -> pd.DataFrame:
    cols = [
        "sample_id",
        "image_path",
        "group_plot_rep_n",
        "variety",
        "nitrogen",
        "view",
        "plant",
        "plot_id",
        "rep",
    ]
    part = df.iloc[indices][[col for col in cols if col in df.columns]].copy()
    part["repeat"] = repeat
    part["split"] = split_name
    part["model"] = "select80_svm_linear_c0p1"
    part[target] = df.iloc[indices][target].astype(float).to_numpy()
    part["NUtE"] = part[target]
    part["threshold"] = threshold
    part["y_true"] = (df.iloc[indices][target].astype(float).to_numpy() > threshold).astype(int)
    part["y_pred"] = np.asarray(model.predict(df.iloc[indices][feature_cols]), dtype=int)
    part["y_score"] = score_from_estimator(model, df.iloc[indices][feature_cols])
    part["confidence"] = confidence(part["y_score"]).to_numpy()
    return part


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = load_dataset(args)
    varieties = np.array(sorted(df["variety"].astype(str).unique()), dtype=object)
    estimator = make_candidates(args.seed)[args.model]

    split_metric_rows: list[dict[str, object]] = []
    selective_rows: list[dict[str, object]] = []
    prediction_parts: list[pd.DataFrame] = []
    selected_parts: list[pd.DataFrame] = []
    leakage_rows: list[dict[str, object]] = []

    for repeat in range(1, args.n_repeats + 1):
        variety_split = make_variety_split(
            varieties=varieties,
            repeat=repeat,
            seed=args.seed,
            test_ratio=args.test_variety_ratio,
            val_ratio=args.val_variety_ratio,
        )
        role = assign_roles(df, variety_split)
        leak = {"repeat": repeat, **leakage_summary(df, role)}
        leakage_rows.append(leak)
        if any(value for key, value in leak.items() if key.endswith("_overlap")):
            raise RuntimeError(f"Leakage detected in repeat {repeat}: {leak}")

        train_idx = np.flatnonzero(role.eq("train").to_numpy())
        val_idx = np.flatnonzero(role.eq("val").to_numpy())
        test_idx = np.flatnonzero(role.eq("test").to_numpy())
        threshold = train_group_median(df.iloc[train_idx], args.target)
        y_train = (df.iloc[train_idx][args.target].astype(float).to_numpy() > threshold).astype(int)

        model = clone(estimator)
        model.fit(df.iloc[train_idx][feature_cols], y_train)

        split_frames = {
            "train": prediction_frame(df, feature_cols, model, train_idx, "train", repeat, threshold, args.target),
            "val": prediction_frame(df, feature_cols, model, val_idx, "val", repeat, threshold, args.target),
            "test": prediction_frame(df, feature_cols, model, test_idx, "test", repeat, threshold, args.target),
        }
        prediction_parts.extend(split_frames.values())
        for split_name, frame in split_frames.items():
            split_metric_rows.append({"repeat": repeat, "split": split_name, **metrics_for(frame)})

        val = split_frames["val"]
        test = split_frames["test"]
        for coverage in COVERAGES:
            cutoff = -np.inf if coverage >= 1.0 else float(val["confidence"].quantile(1.0 - coverage))
            selected = test[test["confidence"].ge(cutoff)].copy()
            selected["target_coverage"] = coverage
            selected["confidence_cutoff_from_val"] = cutoff
            selected_parts.append(selected)
            selective_rows.append(
                {
                    "repeat": repeat,
                    "target_coverage": coverage,
                    "confidence_cutoff_from_val": cutoff,
                    "test_n": int(len(test)),
                    "actual_coverage": float(len(selected) / len(test)) if len(test) else float("nan"),
                    **metrics_for(selected),
                }
            )
        print(
            f"repeat {repeat:02d}/{args.n_repeats}: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}"
        )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    selected_df = pd.concat(selected_parts, ignore_index=True)
    split_metrics = pd.DataFrame(split_metric_rows)
    selective = pd.DataFrame(selective_rows)
    leakage = pd.DataFrame(leakage_rows)

    predictions.to_csv(out_dir / "unseen_variety_binary_predictions.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(out_dir / "unseen_variety_selective_selected_test_samples.csv", index=False, encoding="utf-8-sig")
    split_metrics.to_csv(out_dir / "unseen_variety_binary_split_metrics.csv", index=False, encoding="utf-8-sig")
    selective.to_csv(out_dir / "unseen_variety_selective_by_repeat.csv", index=False, encoding="utf-8-sig")
    leakage.to_csv(out_dir / "unseen_variety_binary_leakage_check.csv", index=False, encoding="utf-8-sig")

    metric_summary_rows: list[dict[str, object]] = []
    for split_name, sub in split_metrics.groupby("split"):
        row: dict[str, object] = {"split": split_name, "repeats": int(sub["repeat"].nunique())}
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "auc", "score_true_pearson", "score_true_spearman"]:
            stats = summarize(sub[metric])
            for key, value in stats.items():
                row[f"{metric}_{key}"] = value
        metric_summary_rows.append(row)
    metric_summary = pd.DataFrame(metric_summary_rows).sort_values("split")
    metric_summary.to_csv(out_dir / "unseen_variety_binary_metric_summary.csv", index=False, encoding="utf-8-sig")

    selective_summary_rows: list[dict[str, object]] = []
    for coverage, sub in selective.groupby("target_coverage"):
        row: dict[str, object] = {
            "target_coverage": float(coverage),
            "actual_coverage_mean": float(sub["actual_coverage"].mean()),
            "selected_n_mean": float(sub["n"].mean()),
        }
        for metric in ["accuracy", "balanced_accuracy", "macro_f1", "auc", "pred_high_precision", "pred_low_precision"]:
            stats = summarize(sub[metric])
            for key, value in stats.items():
                row[f"{metric}_{key}"] = value
        selective_summary_rows.append(row)
    selective_summary = pd.DataFrame(selective_summary_rows).sort_values("target_coverage")
    selective_summary.to_csv(out_dir / "unseen_variety_selective_summary.csv", index=False, encoding="utf-8-sig")

    test_summary = metric_summary[metric_summary["split"].eq("test")].iloc[0]
    leakage_total = int(
        leakage[
            [
                "variety_train_val_overlap",
                "variety_train_test_overlap",
                "variety_val_test_overlap",
                "group_train_val_overlap",
                "group_train_test_overlap",
                "group_val_test_overlap",
            ]
        ].to_numpy().sum()
    )

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    x = selective_summary["actual_coverage_mean"] * 100
    ax.errorbar(
        x,
        selective_summary["accuracy_mean"],
        yerr=selective_summary["accuracy_std"],
        marker="o",
        lw=2.3,
        capsize=3,
        color="#0B7A53",
        label="Accuracy mean +/- sd",
    )
    ax.plot(x, selective_summary["auc_mean"], marker="o", lw=1.9, color="#2D6A9F", label="AUC mean")
    ax.axhline(test_summary["accuracy_mean"], color="#0B7A53", lw=1.2, ls="--", alpha=0.65, label="Full coverage mean")
    ax.set_xlabel("Mean selected unseen-variety test coverage (%)")
    ax.set_ylabel("Metric")
    ax.set_ylim(0.50, max(0.84, float(selective_summary["accuracy_mean"].max()) + 0.08))
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("Unseen-variety selective high/low screening", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "unseen_variety_selective_accuracy_by_coverage.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.hist(split_metrics[split_metrics["split"].eq("test")]["accuracy"], bins=8, color="#0B7A53", alpha=0.75, edgecolor="white")
    ax.axvline(test_summary["accuracy_mean"], color="#E47B00", lw=2.3, label=f"Mean {test_summary['accuracy_mean']:.3f}")
    ax.set_xlabel("Unseen-variety test accuracy")
    ax.set_ylabel("Repeat count")
    ax.set_title("Unseen-variety binary accuracy distribution", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "unseen_variety_binary_accuracy_distribution.png", dpi=220)
    plt.close(fig)

    payload = {
        "task": "NUtE high/low screening under strict unseen-variety split",
        "model": args.model,
        "n_repeats": args.n_repeats,
        "features": len(feature_cols),
        "varieties": int(len(varieties)),
        "test_summary": test_summary.to_dict(),
        "selective_summary": selective_summary.to_dict(orient="records"),
        "total_leakage_overlap": leakage_total,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Unseen-Variety NUtE High/Low Screening and Selective Prediction",
        "",
        "This companion analysis evaluates the high/low screening task when test varieties are completely absent from training.",
        "It uses the same repeated variety-held-out split design as the continuous unseen-variety check.",
        "",
        f"- Model: `{args.model}`",
        f"- Repeats: `{args.n_repeats}`",
        f"- Varieties: `{len(varieties)}`",
        f"- Total variety/group leakage overlap: `{leakage_total}`",
        "",
        "## Full-Coverage Test Summary",
        "",
        "| Accuracy | Balanced Acc | Macro-F1 | AUC | Pearson(score, NUtE) | Spearman(score, NUtE) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {test_summary['accuracy_mean']:.3f} +/- {test_summary['accuracy_std']:.3f} "
            f"| {test_summary['balanced_accuracy_mean']:.3f} +/- {test_summary['balanced_accuracy_std']:.3f} "
            f"| {test_summary['macro_f1_mean']:.3f} +/- {test_summary['macro_f1_std']:.3f} "
            f"| {test_summary['auc_mean']:.3f} +/- {test_summary['auc_std']:.3f} "
            f"| {test_summary['score_true_pearson_mean']:.3f} "
            f"| {test_summary['score_true_spearman_mean']:.3f} |"
        ),
        "",
        "## Selective Prediction Summary",
        "",
        "| Target coverage | Actual coverage | Acc mean | Acc std | AUC mean | Pred-high precision | Pred-low precision |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in selective_summary.iterrows():
        lines.append(
            "| {target_coverage:.0%} | {actual_coverage_mean:.1%} | {accuracy_mean:.3f} | {accuracy_std:.3f} | {auc_mean:.3f} | {pred_high_precision_mean:.3f} | {pred_low_precision_mean:.3f} |".format(
                **row.to_dict()
            )
        )
    best = selective_summary.sort_values(["accuracy_mean", "actual_coverage_mean"], ascending=[False, True]).iloc[0]
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Full unseen-variety high/low accuracy is `{test_summary['accuracy_mean']:.3f}` on average.",
            f"- Best mean selective accuracy is `{best['accuracy_mean']:.3f}` at `{best['actual_coverage_mean']:.1%}` mean coverage.",
            "- This is stricter than the fixed group split. If the result is lower, it should be reported as the boundary of current generalization.",
            "- The formal conclusion should remain screening-level: transferable signal exists, but new-variety deployment still needs more data and validation.",
            "",
            "## Figures",
            "",
            "- `figures/unseen_variety_selective_accuracy_by_coverage.png`",
            "- `figures/unseen_variety_binary_accuracy_distribution.png`",
        ]
    )
    (out_dir / "UNSEEN_VARIETY_BINARY_SELECTIVE_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(metric_summary.to_string(index=False))
    print(selective_summary.to_string(index=False))
    print(f"Total variety/group leakage overlap: {leakage_total}")
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
