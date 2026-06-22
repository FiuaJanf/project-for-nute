"""Group-level multi-image score aggregation for corrected 6.11 NUtE high/low.

This experiment trains a fixed image-level classifier on all available
view/plant images, then aggregates image high-scores within each
`group_plot_rep_n`. It checks whether multiple images per biological group make
the NUtE high/low screening more stable than the V10/PL1 single-image baseline.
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

from evaluate_binary_efficiency_classification import normalize_path_series, score_from_estimator, svm_linear_pipeline


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = ROOT / "outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_allviews_features.csv"
DEFAULT_SPLITS = ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_V10_PRED = (
    ROOT
    / "outputs/target_probe/binary_nute_611_v10_pl1_overfit_control"
    / "overfit_control_train_val_test_predictions.csv"
)
DEFAULT_OUT = ROOT / "outputs/target_probe/group_level_score_aggregation_nute_611"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--v10-predictions", default=str(DEFAULT_V10_PRED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--select-k", type=int, default=80)
    parser.add_argument("--c", type=float, default=0.10)
    parser.add_argument(
        "--feature-sets",
        default="regular,regular_plus_unet",
        help="Comma-separated from regular,unet_only,regular_plus_unet.",
    )
    return parser


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def metric_row(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty or frame["y_true"].nunique() < 2:
        return {
            "n": int(len(frame)),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "macro_f1": float("nan"),
            "auc": float("nan"),
            "positive_rate": float(frame["y_true"].mean()) if not frame.empty else float("nan"),
            "mean_images_per_group": float(frame["image_count"].mean()) if "image_count" in frame else 1.0,
        }
    return {
        "n": int(len(frame)),
        "accuracy": float(accuracy_score(frame["y_true"], frame["y_pred"])),
        "balanced_accuracy": float(balanced_accuracy_score(frame["y_true"], frame["y_pred"])),
        "macro_f1": float(f1_score(frame["y_true"], frame["y_pred"], average="macro", zero_division=0)),
        "auc": float(roc_auc_score(frame["y_true"], frame["y_score"])),
        "positive_rate": float(frame["y_true"].mean()),
        "mean_images_per_group": float(frame["image_count"].mean()) if "image_count" in frame else 1.0,
    }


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


def feature_groups(feature_cols: list[str], requested: list[str]) -> dict[str, list[str]]:
    groups = {
        "regular": [col for col in feature_cols if not col.startswith("f_unet_")],
        "unet_only": [col for col in feature_cols if col.startswith("f_unet_")],
        "regular_plus_unet": list(feature_cols),
    }
    out = {name: groups[name] for name in requested if name in groups and groups[name]}
    if not out:
        raise ValueError(f"No valid feature sets requested from {requested}")
    return out


def train_threshold(df: pd.DataFrame, fold_col: str, target: str) -> float:
    train_groups = (
        df[df[fold_col].eq("train")][["group_plot_rep_n", target]]
        .drop_duplicates("group_plot_rep_n")
        .reset_index(drop=True)
    )
    return float(train_groups[target].astype(float).quantile(0.50))


def aggregate_scores(image_pred: pd.DataFrame, method: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (fold, split, group), sub in image_pred.groupby(["fold", "split", "group_plot_rep_n"], dropna=False):
        scores = sub["y_score"].astype(float).to_numpy()
        pred = sub["y_pred"].astype(int).to_numpy()
        confidence = np.abs(scores - 0.5)
        if method == "mean_score":
            score = float(np.mean(scores))
        elif method == "median_score":
            score = float(np.median(scores))
        elif method == "vote_fraction":
            score = float(np.mean(pred))
        elif method == "confidence_weighted_mean":
            if np.sum(confidence) <= 1e-12:
                score = float(np.mean(scores))
            else:
                score = float(np.average(scores, weights=confidence))
        elif method == "max_confidence_score":
            score = float(scores[int(np.argmax(confidence))])
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        first = sub.iloc[0]
        rows.append(
            {
                "fold": int(fold),
                "split": split,
                "group_plot_rep_n": group,
                "plot_id": first.get("plot_id", ""),
                "rep": first.get("rep", ""),
                "nitrogen": first.get("nitrogen", ""),
                "variety": first.get("variety", ""),
                "NUtE": float(first["NUtE"]),
                "y_true": int(first["y_true"]),
                "y_score": score,
                "image_count": int(len(sub)),
                "views": ",".join(sorted(map(str, sub["view"].dropna().unique()))) if "view" in sub else "",
                "plants": ",".join(sorted(map(str, sub["plant"].dropna().unique()))) if "plant" in sub else "",
            }
        )
    return pd.DataFrame(rows)


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    group_cols = ["source", "feature_set", "unit", "agg_method", "threshold_policy"]
    metric_cols = ["n", "accuracy", "balanced_accuracy", "macro_f1", "auc", "positive_rate", "mean_images_per_group"]
    for keys, sub in metrics.groupby(group_cols, dropna=False):
        row: dict[str, object] = dict(zip(group_cols, keys))
        row["folds"] = int(sub["fold"].nunique())
        for metric in metric_cols:
            values = pd.to_numeric(sub[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else math.nan
        records.append(row)
    return pd.DataFrame(records).sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False])


def add_metric(
    rows: list[dict[str, object]],
    frame: pd.DataFrame,
    fold: int,
    source: str,
    feature_set: str,
    unit: str,
    agg_method: str,
    threshold_policy: str,
) -> None:
    rows.append(
        {
            "fold": fold,
            "source": source,
            "feature_set": feature_set,
            "unit": unit,
            "agg_method": agg_method,
            "threshold_policy": threshold_policy,
            **metric_row(frame),
        }
    )


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    all_feature_cols = [col for col in features.columns if col.startswith("f_")]
    selected_feature_sets = feature_groups(all_feature_cols, split_csv(args.feature_sets))

    metric_rows: list[dict[str, object]] = []
    threshold_rows: list[dict[str, object]] = []
    image_predictions: list[pd.DataFrame] = []
    group_predictions: list[pd.DataFrame] = []

    for fold in range(1, args.n_folds + 1):
        split = pd.read_csv(Path(args.splits_dir) / f"fold_{fold}.csv")
        split["image_path_key"] = normalize_path_series(split["image_path"])
        df = split.merge(features[["image_path_key", *all_feature_cols]], on="image_path_key", how="inner")
        df = df.dropna(subset=[args.target, "group_plot_rep_n"]).reset_index(drop=True)
        df[all_feature_cols] = df[all_feature_cols].replace([np.inf, -np.inf], np.nan)
        fold_col = f"fold_{fold}"
        threshold = train_threshold(df, fold_col, args.target)
        y_all = (df[args.target].astype(float).to_numpy() > threshold).astype(int)

        for feature_set, cols in selected_feature_sets.items():
            k = min(args.select_k, len(cols))
            model = svm_linear_pipeline(k, args.c, args.seed)
            train_mask = df[fold_col].eq("train").to_numpy()
            model.fit(df.loc[train_mask, cols], y_all[train_mask])

            fold_image_parts: list[pd.DataFrame] = []
            for split_name in ["val", "test"]:
                mask = df[fold_col].eq(split_name).to_numpy()
                part_cols = [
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
                part = df.loc[mask, [col for col in part_cols if col in df.columns]].copy()
                part["fold"] = fold
                part["split"] = split_name
                part["source"] = "allviews_image_model"
                part["feature_set"] = feature_set
                part["y_true"] = y_all[mask]
                part["y_pred"] = np.asarray(model.predict(df.loc[mask, cols]), dtype=int)
                part["y_score"] = score_from_estimator(model, df.loc[mask, cols])
                part["image_count"] = 1
                fold_image_parts.append(part)
                image_predictions.append(part)

                add_metric(
                    metric_rows,
                    part,
                    fold,
                    "allviews_image_model",
                    feature_set,
                    "image_level",
                    "single_image",
                    "default_0p5",
                )

            fold_image_pred = pd.concat(fold_image_parts, ignore_index=True)
            for method in [
                "mean_score",
                "median_score",
                "vote_fraction",
                "confidence_weighted_mean",
                "max_confidence_score",
            ]:
                aggregated = aggregate_scores(fold_image_pred, method)
                val = aggregated[aggregated["split"].eq("val")].copy()
                test = aggregated[aggregated["split"].eq("test")].copy()

                for policy, decision_threshold in [("default_0p5", 0.5)]:
                    for frame in [val, test]:
                        scored = frame.copy()
                        scored["source"] = "allviews_image_model"
                        scored["feature_set"] = feature_set
                        scored["unit"] = "group_level"
                        scored["agg_method"] = method
                        scored["threshold_policy"] = policy
                        scored["decision_threshold"] = decision_threshold
                        scored["y_pred"] = (scored["y_score"] >= decision_threshold).astype(int)
                        group_predictions.append(scored)
                        if scored["split"].iloc[0] == "test":
                            add_metric(
                                metric_rows,
                                scored,
                                fold,
                                "allviews_image_model",
                                feature_set,
                                "group_level",
                                method,
                                policy,
                            )

                calibrated_threshold, val_bal = choose_threshold(val["y_true"].to_numpy(), val["y_score"].to_numpy())
                threshold_rows.append(
                    {
                        "fold": fold,
                        "source": "allviews_image_model",
                        "feature_set": feature_set,
                        "agg_method": method,
                        "threshold": calibrated_threshold,
                        "val_balanced_accuracy": val_bal,
                    }
                )
                for frame in [val, test]:
                    scored = frame.copy()
                    scored["source"] = "allviews_image_model"
                    scored["feature_set"] = feature_set
                    scored["unit"] = "group_level"
                    scored["agg_method"] = method
                    scored["threshold_policy"] = "val_calibrated"
                    scored["decision_threshold"] = calibrated_threshold
                    scored["y_pred"] = (scored["y_score"] >= calibrated_threshold).astype(int)
                    group_predictions.append(scored)
                    if scored["split"].iloc[0] == "test":
                        add_metric(
                            metric_rows,
                            scored,
                            fold,
                            "allviews_image_model",
                            feature_set,
                            "group_level",
                            method,
                            "val_calibrated",
                        )
        print(f"fold {fold}/{args.n_folds} done")

    v10_pred_path = Path(args.v10_predictions)
    if v10_pred_path.exists():
        v10 = pd.read_csv(v10_pred_path)
        v10 = v10[
            v10["mode"].eq("median_all")
            & v10["model"].eq("select80_svm_linear_c0p1")
            & v10["split"].isin(["val", "test"])
        ].copy()
        v10["source"] = "v10_pl1_main_baseline"
        v10["feature_set"] = "hand_701_v10_pl1"
        v10["unit"] = "group_level"
        v10["agg_method"] = "single_image"
        v10["image_count"] = 1
        for fold, fold_df in v10.groupby("fold"):
            val = fold_df[fold_df["split"].eq("val")]
            test = fold_df[fold_df["split"].eq("test")]
            for policy, threshold in [("default_0p5", 0.5)]:
                scored = test.copy()
                scored["threshold_policy"] = policy
                scored["decision_threshold"] = threshold
                scored["y_pred"] = (scored["y_score"] >= threshold).astype(int)
                add_metric(
                    metric_rows,
                    scored,
                    int(fold),
                    "v10_pl1_main_baseline",
                    "hand_701_v10_pl1",
                    "group_level",
                    "single_image",
                    policy,
                )
            calibrated_threshold, val_bal = choose_threshold(val["y_true"].to_numpy(), val["y_score"].to_numpy())
            threshold_rows.append(
                {
                    "fold": int(fold),
                    "source": "v10_pl1_main_baseline",
                    "feature_set": "hand_701_v10_pl1",
                    "agg_method": "single_image",
                    "threshold": calibrated_threshold,
                    "val_balanced_accuracy": val_bal,
                }
            )
            scored = test.copy()
            scored["threshold_policy"] = "val_calibrated"
            scored["decision_threshold"] = calibrated_threshold
            scored["y_pred"] = (scored["y_score"] >= calibrated_threshold).astype(int)
            add_metric(
                metric_rows,
                scored,
                int(fold),
                "v10_pl1_main_baseline",
                "hand_701_v10_pl1",
                "group_level",
                "single_image",
                "val_calibrated",
            )
            group_predictions.append(scored)

    metrics_df = pd.DataFrame(metric_rows)
    test_summary = summarize(metrics_df)
    image_pred_df = pd.concat(image_predictions, ignore_index=True) if image_predictions else pd.DataFrame()
    group_pred_df = pd.concat(group_predictions, ignore_index=True) if group_predictions else pd.DataFrame()
    thresholds_df = pd.DataFrame(threshold_rows)

    metrics_df.to_csv(out_dir / "group_aggregation_fold_metrics.csv", index=False, encoding="utf-8-sig")
    test_summary.to_csv(out_dir / "group_aggregation_summary.csv", index=False, encoding="utf-8-sig")
    image_pred_df.to_csv(out_dir / "allviews_image_predictions.csv", index=False, encoding="utf-8-sig")
    group_pred_df.to_csv(out_dir / "group_aggregation_predictions.csv", index=False, encoding="utf-8-sig")
    thresholds_df.to_csv(out_dir / "group_aggregation_thresholds.csv", index=False, encoding="utf-8-sig")

    plot = test_summary[
        test_summary["unit"].eq("group_level")
        & test_summary["threshold_policy"].eq("default_0p5")
    ].copy()
    plot["label"] = plot["source"] + "\n" + plot["feature_set"] + "\n" + plot["agg_method"]
    plot = plot.sort_values("accuracy_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(11.0, 6.0))
    y = np.arange(len(plot))
    ax.barh(y, plot["accuracy_mean"], color="#0B7A53", alpha=0.82, label="Accuracy")
    ax.scatter(plot["auc_mean"], y, color="#E47B00", s=42, label="AUC")
    ax.set_yticks(y, plot["label"])
    ax.set_xlim(0.55, max(0.80, float(plot[["accuracy_mean", "auc_mean"]].max().max()) + 0.03))
    ax.set_xlabel("Mean test metric across folds")
    ax.set_title("Group-level aggregation from multiple images", fontweight="bold")
    ax.grid(axis="x", color="#D8E7DF")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "group_aggregation_accuracy_auc.png", dpi=220)
    plt.close(fig)

    top = test_summary[
        test_summary["unit"].eq("group_level")
        & test_summary["threshold_policy"].isin(["default_0p5", "val_calibrated"])
    ].copy()
    top["label"] = top["feature_set"] + " / " + top["agg_method"] + " / " + top["threshold_policy"]
    top = top.sort_values("accuracy_mean", ascending=False).head(14).sort_values("accuracy_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.0))
    y = np.arange(len(top))
    ax.barh(y, top["accuracy_mean"], color="#2D6A9F", alpha=0.80)
    ax.set_yticks(y, top["label"])
    ax.set_xlim(0.55, max(0.80, float(top["accuracy_mean"].max()) + 0.03))
    ax.set_xlabel("Mean test accuracy")
    ax.set_title("Best group-level policies including validation-calibrated thresholds", fontweight="bold")
    ax.grid(axis="x", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(fig_dir / "group_aggregation_top_policies.png", dpi=220)
    plt.close(fig)

    payload = {
        "task": "group-level multi-image score aggregation for NUtE high/low",
        "feature_source": str(Path(args.features_csv).relative_to(ROOT)) if Path(args.features_csv).is_relative_to(ROOT) else str(args.features_csv),
        "summary": test_summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    best_default = (
        test_summary[
            test_summary["unit"].eq("group_level")
            & test_summary["threshold_policy"].eq("default_0p5")
        ]
        .sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False])
        .iloc[0]
    )
    best_any = (
        test_summary[test_summary["unit"].eq("group_level")]
        .sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False])
        .iloc[0]
    )

    lines = [
        "# Group-Level Multi-Image Score Aggregation for NUtE High/Low",
        "",
        "This experiment trains a fixed image-level model on all available view/plant images, then aggregates image high-scores by `group_plot_rep_n`.",
        "It tests whether multiple images make group-level NUtE screening more reliable.",
        "",
        "## Test Summary",
        "",
        "| Source | Feature set | Unit | Aggregation | Threshold | Images/group | Accuracy | Balanced Acc | AUC |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in test_summary.iterrows():
        lines.append(
            "| {source} | {feature_set} | {unit} | {agg_method} | {threshold_policy} | {mean_images_per_group_mean:.1f} | {accuracy_mean:.3f} | {balanced_accuracy_mean:.3f} | {auc_mean:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- Best default-threshold group policy: `{best_default['feature_set']} / {best_default['agg_method']}` with accuracy `{best_default['accuracy_mean']:.3f}` and AUC `{best_default['auc_mean']:.3f}`.",
            f"- Best policy including validation-calibrated thresholds: `{best_any['feature_set']} / {best_any['agg_method']} / {best_any['threshold_policy']}` with accuracy `{best_any['accuracy_mean']:.3f}` and AUC `{best_any['auc_mean']:.3f}`.",
            "- If multi-image aggregation does not beat the V10/PL1 baseline, the current demo should not claim that more images automatically improve NUtE screening.",
            "- If it helps only with validation-calibrated thresholds, report it as diagnostic rather than the formal main result.",
            "",
            "## Figures",
            "",
            "- `figures/group_aggregation_accuracy_auc.png`",
            "- `figures/group_aggregation_top_policies.png`",
        ]
    )
    (out_dir / "GROUP_LEVEL_SCORE_AGGREGATION_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(test_summary.to_string(index=False))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
