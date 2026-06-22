"""Nitrogen-treatment diagnostic for corrected 6.11 NUtE high/low screening.

This is a diagnostic experiment. It checks whether the weaker 0N/LN test
performance comes from a score-calibration issue, or from insufficient
treatment-specific signal.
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

from evaluate_binary_efficiency_classification import (
    DEFAULT_FEATURES,
    DEFAULT_SPLITS,
    label_values,
    load_fold,
    make_candidates,
    score_from_estimator,
    thresholds,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "outputs/target_probe/nitrogen_treatment_diagnostic_nute_611"
TREATMENTS = ["0N", "LN", "HN"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--mode", default="median_all")
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--cohort", default="all")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="select80_svm_linear_c0p1")
    return parser


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {
            "n": int(len(y_true)),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "auc": float("nan"),
            "positive_rate": float(np.mean(y_true == 1)) if len(y_true) else float("nan"),
            "recall_low": float("nan"),
            "recall_high": float("nan"),
        }
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_score)) if y_score is not None else float("nan"),
        "positive_rate": float(np.mean(y_true == 1)),
    }
    low = y_true == 0
    high = y_true == 1
    out["recall_low"] = float(np.mean(y_pred[low] == 0)) if low.any() else float("nan")
    out["recall_high"] = float(np.mean(y_pred[high] == 1)) if high.any() else float("nan")
    return out


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5, float("nan")
    scores = np.asarray(y_score, dtype=float)
    unique = np.unique(scores[np.isfinite(scores)])
    if len(unique) == 0:
        return 0.5, float("nan")
    mids = (unique[:-1] + unique[1:]) / 2.0 if len(unique) > 1 else unique
    candidates = np.unique(np.concatenate(([0.5], unique, mids)))
    best_threshold = 0.5
    best_bal = -np.inf
    best_acc = -np.inf
    for threshold in candidates:
        pred = (scores >= threshold).astype(int)
        bal = balanced_accuracy_score(y_true, pred)
        acc = accuracy_score(y_true, pred)
        if (bal > best_bal + 1e-12) or (
            abs(bal - best_bal) <= 1e-12 and (acc > best_acc + 1e-12 or abs(threshold - 0.5) < abs(best_threshold - 0.5))
        ):
            best_threshold = float(threshold)
            best_bal = float(bal)
            best_acc = float(acc)
    return best_threshold, best_bal


def group_median_threshold(df: pd.DataFrame, target: str, mask: np.ndarray) -> float:
    groups = df.loc[mask, ["group_plot_rep_n", target]].drop_duplicates("group_plot_rep_n")
    return float(groups[target].astype(float).quantile(0.50))


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    group_cols = ["strategy", "label_scope", "treatment"]
    metric_cols = ["n", "accuracy", "balanced_accuracy", "macro_f1", "auc", "positive_rate", "recall_low", "recall_high"]
    for keys, sub in metrics.groupby(group_cols, dropna=False):
        row: dict[str, object] = dict(zip(group_cols, keys))
        row["folds"] = int(sub["fold"].nunique())
        for metric in metric_cols:
            values = pd.to_numeric(sub[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else math.nan
        records.append(row)
    return pd.DataFrame(records).sort_values(["label_scope", "treatment", "strategy"]).reset_index(drop=True)


def append_prediction_rows(
    rows: list[pd.DataFrame],
    df: pd.DataFrame,
    mask: np.ndarray,
    fold: int,
    split: str,
    strategy: str,
    label_scope: str,
    treatment: str,
    threshold: float,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> None:
    cols = ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant", "variety", "group_plot_rep_n", "NUtE"]
    out = df.loc[mask, [col for col in cols if col in df.columns]].copy()
    out["fold"] = fold
    out["split"] = split
    out["strategy"] = strategy
    out["label_scope"] = label_scope
    out["treatment"] = treatment
    out["threshold"] = threshold
    out["y_true"] = y_true
    out["y_pred"] = y_pred
    out["y_score"] = y_score
    rows.append(out)


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features_csv)
    features["image_path_key"] = features["image_path"].astype(str).str.replace("\\", "/", regex=False)
    feature_cols = [col for col in features.columns if col.startswith("f_")]
    estimator = make_candidates(args.seed)[args.model]

    metric_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    for fold in range(1, args.n_folds + 1):
        df = load_fold(
            features,
            feature_cols,
            Path(args.splits_dir),
            fold,
            args.view,
            args.plant,
            args.target,
            args.cohort,
        )
        fold_col = f"fold_{fold}"
        train_mask = df[fold_col].eq("train").to_numpy()
        val_mask = df[fold_col].eq("val").to_numpy()
        test_mask = df[fold_col].eq("test").to_numpy()

        train_groups = df.loc[train_mask, ["group_plot_rep_n", args.target]].drop_duplicates()
        low_cut, high_cut = thresholds(train_groups, args.target, args.mode)
        y_global = label_values(df[args.target].astype(float).to_numpy(), args.mode, low_cut, high_cut)

        global_model = clone(estimator)
        global_model.fit(df.loc[train_mask, feature_cols], y_global[train_mask])
        global_scores = score_from_estimator(global_model, df[feature_cols])

        for treatment in TREATMENTS:
            treat_mask = df["nitrogen"].astype(str).eq(treatment).to_numpy()
            for split_name, split_mask in [("val", val_mask), ("test", test_mask)]:
                mask = treat_mask & split_mask
                y_true = y_global[mask]
                y_score = global_scores[mask]
                y_pred = (y_score >= 0.5).astype(int)
                metric_rows.append(
                    {
                        "fold": fold,
                        "split": split_name,
                        "strategy": "global_model_default_0p5",
                        "label_scope": "global_median_label",
                        "treatment": treatment,
                        "decision_threshold": 0.5,
                        **metric_row(y_true, y_pred, y_score),
                    }
                )
                append_prediction_rows(
                    prediction_frames,
                    df,
                    mask,
                    fold,
                    split_name,
                    "global_model_default_0p5",
                    "global_median_label",
                    treatment,
                    0.5,
                    y_true,
                    y_pred,
                    y_score,
                )

            val_treat_mask = treat_mask & val_mask
            test_treat_mask = treat_mask & test_mask
            calibrated_threshold, val_bal = choose_threshold(y_global[val_treat_mask], global_scores[val_treat_mask])
            threshold_rows.append(
                {
                    "fold": fold,
                    "treatment": treatment,
                    "strategy": "global_model_treatment_calibrated_threshold",
                    "label_scope": "global_median_label",
                    "threshold": calibrated_threshold,
                    "val_balanced_accuracy_at_threshold": val_bal,
                    "val_n": int(val_treat_mask.sum()),
                    "test_n": int(test_treat_mask.sum()),
                }
            )
            for split_name, split_mask in [("val", val_mask), ("test", test_mask)]:
                mask = treat_mask & split_mask
                y_true = y_global[mask]
                y_score = global_scores[mask]
                y_pred = (y_score >= calibrated_threshold).astype(int)
                metric_rows.append(
                    {
                        "fold": fold,
                        "split": split_name,
                        "strategy": "global_model_treatment_calibrated_threshold",
                        "label_scope": "global_median_label",
                        "treatment": treatment,
                        "decision_threshold": calibrated_threshold,
                        **metric_row(y_true, y_pred, y_score),
                    }
                )
                append_prediction_rows(
                    prediction_frames,
                    df,
                    mask,
                    fold,
                    split_name,
                    "global_model_treatment_calibrated_threshold",
                    "global_median_label",
                    treatment,
                    calibrated_threshold,
                    y_true,
                    y_pred,
                    y_score,
                )

            train_treat_mask = treat_mask & train_mask
            if train_treat_mask.sum() >= 20 and len(np.unique(y_global[train_treat_mask])) == 2:
                treatment_model = clone(estimator)
                treatment_model.fit(df.loc[train_treat_mask, feature_cols], y_global[train_treat_mask])
                for split_name, split_mask in [("val", val_mask), ("test", test_mask)]:
                    mask = treat_mask & split_mask
                    y_true = y_global[mask]
                    y_score = score_from_estimator(treatment_model, df.loc[mask, feature_cols])
                    y_pred = np.asarray(treatment_model.predict(df.loc[mask, feature_cols]), dtype=int)
                    metric_rows.append(
                        {
                            "fold": fold,
                            "split": split_name,
                            "strategy": "treatment_specific_model",
                            "label_scope": "global_median_label",
                            "treatment": treatment,
                            "decision_threshold": 0.5,
                            **metric_row(y_true, y_pred, y_score),
                        }
                    )
                    append_prediction_rows(
                        prediction_frames,
                        df,
                        mask,
                        fold,
                        split_name,
                        "treatment_specific_model",
                        "global_median_label",
                        treatment,
                        0.5,
                        y_true,
                        y_pred,
                        y_score,
                    )

            if train_treat_mask.sum() >= 20:
                within_threshold = group_median_threshold(df, args.target, train_treat_mask)
                y_within = (df[args.target].astype(float).to_numpy() > within_threshold).astype(int)
                if len(np.unique(y_within[train_treat_mask])) == 2:
                    within_model = clone(estimator)
                    within_model.fit(df.loc[train_treat_mask, feature_cols], y_within[train_treat_mask])
                    threshold_rows.append(
                        {
                            "fold": fold,
                            "treatment": treatment,
                            "strategy": "treatment_specific_model",
                            "label_scope": "within_treatment_median_label",
                            "threshold": within_threshold,
                            "val_balanced_accuracy_at_threshold": math.nan,
                            "val_n": int((treat_mask & val_mask).sum()),
                            "test_n": int((treat_mask & test_mask).sum()),
                        }
                    )
                    for split_name, split_mask in [("val", val_mask), ("test", test_mask)]:
                        mask = treat_mask & split_mask
                        y_true = y_within[mask]
                        y_score = score_from_estimator(within_model, df.loc[mask, feature_cols])
                        y_pred = np.asarray(within_model.predict(df.loc[mask, feature_cols]), dtype=int)
                        metric_rows.append(
                            {
                                "fold": fold,
                                "split": split_name,
                                "strategy": "treatment_specific_model",
                                "label_scope": "within_treatment_median_label",
                                "treatment": treatment,
                                "decision_threshold": 0.5,
                                **metric_row(y_true, y_pred, y_score),
                            }
                        )
                        append_prediction_rows(
                            prediction_frames,
                            df,
                            mask,
                            fold,
                            split_name,
                            "treatment_specific_model",
                            "within_treatment_median_label",
                            treatment,
                            0.5,
                            y_true,
                            y_pred,
                            y_score,
                        )
        print(f"fold {fold}/{args.n_folds} done")

    metrics_df = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    thresholds_df = pd.DataFrame(threshold_rows)
    test_summary = summarize(metrics_df[metrics_df["split"].eq("test")].copy())
    val_summary = summarize(metrics_df[metrics_df["split"].eq("val")].copy())

    metrics_df.to_csv(out_dir / "treatment_diagnostic_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "treatment_diagnostic_predictions.csv", index=False, encoding="utf-8-sig")
    thresholds_df.to_csv(out_dir / "treatment_diagnostic_thresholds.csv", index=False, encoding="utf-8-sig")
    test_summary.to_csv(out_dir / "treatment_diagnostic_test_summary.csv", index=False, encoding="utf-8-sig")
    val_summary.to_csv(out_dir / "treatment_diagnostic_val_summary.csv", index=False, encoding="utf-8-sig")

    global_summary = test_summary[test_summary["label_scope"].eq("global_median_label")].copy()
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    strategies = [
        "global_model_default_0p5",
        "global_model_treatment_calibrated_threshold",
        "treatment_specific_model",
    ]
    labels = ["Global 0.5", "Per-N calibrated", "Per-N model"]
    x = np.arange(len(TREATMENTS))
    width = 0.24
    for i, (strategy, label) in enumerate(zip(strategies, labels)):
        sub = global_summary[global_summary["strategy"].eq(strategy)].set_index("treatment").reindex(TREATMENTS)
        ax.bar(x + (i - 1) * width, sub["accuracy_mean"], width=width, label=label)
    ax.set_xticks(x, TREATMENTS)
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("Test accuracy")
    ax.set_xlabel("Nitrogen treatment")
    ax.set_title("NUtE global high/low: treatment diagnostics", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "treatment_strategy_accuracy.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    for i, (strategy, label) in enumerate(zip(strategies, labels)):
        sub = global_summary[global_summary["strategy"].eq(strategy)].set_index("treatment").reindex(TREATMENTS)
        ax.bar(x + (i - 1) * width, sub["balanced_accuracy_mean"], width=width, label=label)
    ax.set_xticks(x, TREATMENTS)
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("Test balanced accuracy")
    ax.set_xlabel("Nitrogen treatment")
    ax.set_title("Balanced accuracy by treatment and strategy", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "treatment_strategy_balanced_accuracy.png", dpi=220)
    plt.close(fig)

    within = test_summary[test_summary["label_scope"].eq("within_treatment_median_label")].copy()
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    if not within.empty:
        within = within.set_index("treatment").reindex(TREATMENTS)
        ax.bar(np.arange(len(TREATMENTS)), within["accuracy_mean"], color="#0B7A53", alpha=0.82)
    ax.set_xticks(np.arange(len(TREATMENTS)), TREATMENTS)
    ax.set_ylim(0.45, 0.90)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Within-treatment median high/low classification", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(fig_dir / "within_treatment_accuracy.png", dpi=220)
    plt.close(fig)

    payload = {
        "task": "nitrogen treatment diagnostic for NUtE high/low screening",
        "model": args.model,
        "test_summary": test_summary.to_dict(orient="records"),
        "thresholds": thresholds_df.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Nitrogen-Treatment Diagnostic for NUtE High/Low Screening",
        "",
        "This diagnostic checks whether the weak 0N/LN performance can be improved by treatment-specific calibration or treatment-specific models.",
        "It is not a replacement for the main fixed high/low result.",
        "",
        "## Global Median Label: Test Summary",
        "",
        "| Treatment | Strategy | Accuracy | Balanced Acc | AUC | Recall low | Recall high |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in global_summary.sort_values(["treatment", "strategy"]).iterrows():
        lines.append(
            "| {treatment} | {strategy} | {accuracy_mean:.3f} | {balanced_accuracy_mean:.3f} | {auc_mean:.3f} | {recall_low_mean:.3f} | {recall_high_mean:.3f} |".format(
                **row.to_dict()
            )
        )
    if not within.empty:
        lines.extend(
            [
                "",
                "## Within-Treatment Median Label: Test Summary",
                "",
                "| Treatment | Accuracy | Balanced Acc | AUC |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for _, row in within.reset_index().iterrows():
            lines.append(
                "| {treatment} | {accuracy_mean:.3f} | {balanced_accuracy_mean:.3f} | {auc_mean:.3f} |".format(
                    **row.to_dict()
                )
            )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- `global_model_default_0p5` is the current main task evaluated by treatment.",
            "- `global_model_treatment_calibrated_threshold` keeps the same model but chooses a treatment-specific score threshold on validation folds.",
            "- `treatment_specific_model` trains a separate model inside each nitrogen treatment.",
            "- If calibration improves 0N/LN only slightly, the bottleneck is likely not just threshold shift.",
            "- Within-treatment labels answer a different question: high/low relative to the same nitrogen environment.",
            "",
            "## Figures",
            "",
            "- `figures/treatment_strategy_accuracy.png`",
            "- `figures/treatment_strategy_balanced_accuracy.png`",
            "- `figures/within_treatment_accuracy.png`",
        ]
    )
    (out_dir / "NITROGEN_TREATMENT_DIAGNOSTIC_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(test_summary.to_string(index=False))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
