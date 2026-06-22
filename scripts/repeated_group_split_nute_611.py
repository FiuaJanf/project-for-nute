"""Repeated group split stability check for corrected 6.11 NUtE high/low screening.

This script keeps the model family fixed and repeatedly resamples group-level
train/validation/test splits. The goal is not to search for a better model, but
to check whether the NUtE high/low signal survives different leakage-free group
splits.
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
from sklearn.model_selection import StratifiedShuffleSplit

from evaluate_binary_efficiency_classification import (
    make_candidates,
    normalize_path_series,
    score_from_estimator,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = (
    ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_METADATA = ROOT / "outputs/splits/nute_6_11_75_15_10/metadata_for_splitting.csv"
DEFAULT_OUT = ROOT / "outputs/target_probe/repeated_group_split_nute_611"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--metadata-csv", default=str(DEFAULT_METADATA))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--seed", type=int, default=611)
    parser.add_argument("--model", default="select80_svm_linear_c0p1")
    return parser


def read_data(features_csv: Path, metadata_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    feature_cols = [col for col in features.columns if col.startswith("f_")]
    metadata = pd.read_csv(metadata_csv)
    metadata = metadata[
        metadata["view"].astype(str).str.upper().eq("V10")
        & metadata["plant"].astype(str).eq("1")
    ].copy()
    metadata["image_path_key"] = normalize_path_series(metadata["image_path"])
    keep_cols = [
        "sample_id",
        "image_path",
        "plot_id",
        "rep",
        "nitrogen",
        "view",
        "plant",
        "variety",
        "Yield",
        "TotalN",
        "NUtE",
        "group_plot_rep_n",
        "group_variety",
        "image_path_key",
    ]
    df = metadata[[col for col in keep_cols if col in metadata.columns]].merge(
        features[["image_path_key", *feature_cols]], on="image_path_key", how="inner"
    )
    df = df.dropna(subset=["NUtE", "group_plot_rep_n"]).reset_index(drop=True)
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df, feature_cols


def split_groups(groups: pd.DataFrame, repeat: int, seed: int) -> dict[str, set[str]]:
    groups = groups.reset_index(drop=True)
    y = (groups["NUtE"].astype(float) > groups["NUtE"].astype(float).median()).astype(int)
    splitter_1 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + repeat * 101)
    train_idx, temp_idx = next(splitter_1.split(groups[["NUtE"]], y))
    temp = groups.iloc[temp_idx].reset_index(drop=True)
    temp_y = y.iloc[temp_idx].reset_index(drop=True)
    splitter_2 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed + repeat * 101 + 1)
    val_rel, test_rel = next(splitter_2.split(temp[["NUtE"]], temp_y))
    train_groups = set(groups.iloc[train_idx]["group_plot_rep_n"].astype(str))
    val_groups = set(temp.iloc[val_rel]["group_plot_rep_n"].astype(str))
    test_groups = set(temp.iloc[test_rel]["group_plot_rep_n"].astype(str))
    return {"train": train_groups, "val": val_groups, "test": test_groups}


def labels_from_train_median(df: pd.DataFrame, train_groups: set[str]) -> tuple[pd.Series, float]:
    train_values = (
        df[df["group_plot_rep_n"].astype(str).isin(train_groups)][["group_plot_rep_n", "NUtE"]]
        .drop_duplicates()["NUtE"]
        .astype(float)
    )
    threshold = float(train_values.quantile(0.50))
    return (df["NUtE"].astype(float) > threshold).astype(int), threshold


def metric_row(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty or frame["y_true"].nunique() < 2:
        return {
            "n": int(len(frame)),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "auc": float("nan"),
            "score_true_pearson": float("nan"),
            "score_true_spearman": float("nan"),
            "positive_rate": float("nan"),
        }
    return {
        "n": int(len(frame)),
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "balanced_accuracy": float(balanced_accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)),
        "auc": float(roc_auc_score(frame["y_true"], frame["y_score"])),
        "score_true_pearson": float(frame["y_score"].corr(frame["NUtE"], method="pearson")),
        "score_true_spearman": float(frame["y_score"].corr(frame["NUtE"], method="spearman")),
        "positive_rate": float(frame["y_true"].mean()),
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


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = read_data(Path(args.features_csv), Path(args.metadata_csv))
    groups = df[["group_plot_rep_n", "NUtE"]].drop_duplicates("group_plot_rep_n").copy()
    estimator = make_candidates(args.seed)[args.model]

    metric_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    leakage_rows: list[dict[str, object]] = []

    for repeat in range(1, args.n_repeats + 1):
        split = split_groups(groups, repeat=repeat, seed=args.seed)
        y_all, threshold = labels_from_train_median(df, split["train"])

        train_mask = df["group_plot_rep_n"].astype(str).isin(split["train"])
        model = clone(estimator)
        model.fit(df.loc[train_mask, feature_cols], y_all[train_mask])

        leak_train_val = len(split["train"] & split["val"])
        leak_train_test = len(split["train"] & split["test"])
        leak_val_test = len(split["val"] & split["test"])
        leakage_rows.append(
            {
                "repeat": repeat,
                "train_groups": len(split["train"]),
                "val_groups": len(split["val"]),
                "test_groups": len(split["test"]),
                "train_val_overlap": leak_train_val,
                "train_test_overlap": leak_train_test,
                "val_test_overlap": leak_val_test,
                "leaking_group_count": leak_train_val + leak_train_test + leak_val_test,
                "train_median_threshold": threshold,
            }
        )

        for split_name in ["train", "val", "test"]:
            mask = df["group_plot_rep_n"].astype(str).isin(split[split_name])
            part = df.loc[mask, [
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
            ]].copy()
            part["repeat"] = repeat
            part["split"] = split_name
            part["model"] = args.model
            part["threshold"] = threshold
            part["y_true"] = y_all[mask].to_numpy()
            part["y_pred"] = np.asarray(model.predict(df.loc[mask, feature_cols]), dtype=int)
            part["y_score"] = score_from_estimator(model, df.loc[mask, feature_cols])
            metrics = metric_row(part)
            metric_rows.append({"repeat": repeat, "split": split_name, **metrics})
            if split_name == "test":
                prediction_rows.append(part)

        print(f"repeat {repeat:02d}/{args.n_repeats} done")

    metrics_df = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    leakage = pd.DataFrame(leakage_rows)

    metrics_df.to_csv(out_dir / "repeated_group_split_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "repeated_group_split_test_predictions.csv", index=False, encoding="utf-8-sig")
    leakage.to_csv(out_dir / "repeated_group_split_leakage_check.csv", index=False, encoding="utf-8-sig")

    test_metrics = metrics_df[metrics_df["split"].eq("test")].copy()
    summary_records = []
    for metric_name in ["accuracy", "balanced_accuracy", "macro_f1", "auc", "score_true_pearson", "score_true_spearman"]:
        rec = {"metric": metric_name, **summarize(test_metrics[metric_name])}
        summary_records.append(rec)
    summary_df = pd.DataFrame(summary_records)
    summary_df.to_csv(out_dir / "repeated_group_split_summary.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    plot_metrics = ["accuracy", "balanced_accuracy", "auc", "score_true_pearson", "score_true_spearman"]
    data = [test_metrics[m].dropna().to_numpy() for m in plot_metrics]
    labels = ["Acc", "Bal Acc", "AUC", "Pearson", "Spearman"]
    parts = ax.violinplot(data, showmeans=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor("#0B7A53")
        body.set_alpha(0.20)
    parts["cmeans"].set_color("#0B7A53")
    ax.boxplot(data, widths=0.16, patch_artist=True, boxprops={"facecolor": "white", "color": "#0B7A53"}, medianprops={"color": "#E47B00"})
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="y", color="#D8E7DF")
    ax.set_title("Repeated leakage-free group splits: test metric distribution", fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "repeated_group_split_metric_distribution.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    train = metrics_df[metrics_df["split"].eq("train")].set_index("repeat")
    val = metrics_df[metrics_df["split"].eq("val")].set_index("repeat")
    gap = train["auc"] - val["auc"]
    ax.hist(gap.dropna(), bins=10, color="#E47B00", alpha=0.75, edgecolor="white")
    ax.axvline(gap.mean(), color="#0B7A53", lw=2.2, label=f"Mean gap {gap.mean():.3f}")
    ax.set_xlabel("Train - validation AUC gap")
    ax.set_ylabel("Repeat count")
    ax.set_title("Repeated group split train-validation AUC gap", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "repeated_group_split_auc_gap.png", dpi=220)
    plt.close(fig)

    leakage_total = int(leakage["leaking_group_count"].sum())
    run_summary = {
        "n_repeats": args.n_repeats,
        "model": args.model,
        "task": "NUtE median_all high/low",
        "split": "repeated 75/15/10 group split, stratified by group-level global median for balance",
        "feature_count": len(feature_cols),
        "test_summary": summary_df.to_dict(orient="records"),
        "total_leaking_group_count": leakage_total,
    }
    (out_dir / "summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Repeated Group Split Stability Check for NUtE High/Low Screening",
        "",
        "This experiment keeps the model fixed (`select80_svm_linear_c0p1`) and repeats leakage-free group splits.",
        "It is not a model search. It checks whether the NUtE high/low signal is stable when the group split changes.",
        "",
        f"- Repeats: `{args.n_repeats}`",
        "- Split: repeated 75/15/10 train/validation/test group split",
        f"- Total leaking group count across repeats: `{leakage_total}`",
        "",
        "## Test Metric Summary",
        "",
        "| Metric | Mean | Std | Median | Q10 | Q90 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary_df.iterrows():
        lines.append(
            "| {metric} | {mean:.3f} | {std:.3f} | {median:.3f} | {q10:.3f} | {q90:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- If the mean accuracy/AUC remains above random under repeated group splits, the project can say the signal is not only a lucky single split.",
            "- If the standard deviation is large, the report should emphasize signal instability and keep the conclusion as screening-level evidence.",
            "- This supports the current cautious storyline: image phenotypes carry NUtE-related signal, but the signal is not strong enough for precise measurement.",
            "",
            "## Figures",
            "",
            "- `figures/repeated_group_split_metric_distribution.png`",
            "- `figures/repeated_group_split_auc_gap.png`",
        ]
    )
    (out_dir / "REPEATED_GROUP_SPLIT_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary_df.to_string(index=False))
    print(f"Total leaking group count: {leakage_total}")
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
