"""Feature-group ablation for corrected 6.11 NUtE high/low screening.

This experiment keeps the current classifier family fixed and compares which
hand-crafted feature groups carry the NUtE high/low signal.  It is meant for
biological interpretation, not leaderboard search.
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

from evaluate_binary_efficiency_classification import (
    label_values,
    load_fold,
    metrics,
    normalize_path_series,
    score_from_estimator,
    svm_linear_pipeline,
    thresholds,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = (
    ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_SPLITS = ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_OUT = ROOT / "outputs/target_probe/feature_group_ablation_nute_611"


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
    parser.add_argument("--select-k", type=int, default=80)
    parser.add_argument("--c", type=float, default=0.10)
    return parser


def starts_any(col: str, prefixes: tuple[str, ...]) -> bool:
    return any(col.startswith(prefix) for prefix in prefixes)


def contains_any(col: str, needles: tuple[str, ...]) -> bool:
    lower = col.lower()
    return any(needle in lower for needle in needles)


def build_feature_groups(feature_cols: list[str]) -> dict[str, list[str]]:
    color = [
        col
        for col in feature_cols
        if starts_any(col, ("f_rgb_", "f_hsv_", "f_lab_", "f_color_"))
    ]
    vegetation = [
        col
        for col in feature_cols
        if starts_any(col, ("f_index_", "f_seg0_", "f_seg1_", "f_seg2_", "f_grad_"))
    ]
    texture = [
        col
        for col in feature_cols
        if starts_any(
            col,
            (
                "f_gabor_",
                "f_lbp_",
                "f_glcm_",
                "f_gray_",
                "f_edge_",
                "f_laplacian",
                "f_sobel",
            ),
        )
    ]
    shape = [
        col
        for col in feature_cols
        if starts_any(
            col,
            (
                "f_area_",
                "f_bbox_",
                "f_extent",
                "f_perimeter",
                "f_circularity",
                "f_solidity",
                "f_contour",
            ),
        )
    ]
    greenness_yellow = [
        col
        for col in feature_cols
        if contains_any(
            col,
            (
                "yellow",
                "green_fraction",
                "green_red",
                "red_green",
                "green_minus",
                "g_ratio",
                "exg",
                "gli",
                "ngrdi",
            ),
        )
    ]
    groups = {
        "all_701": list(feature_cols),
        "color_rgb_hsv_lab": color,
        "vegetation_indices": vegetation,
        "texture_gabor_lbp_glcm": texture,
        "shape_mask_geometry": shape,
        "greenness_yellow_index": greenness_yellow,
        "color_plus_indices": sorted(set(color) | set(vegetation)),
        "color_plus_texture": sorted(set(color) | set(texture)),
    }
    return {name: cols for name, cols in groups.items() if cols}


def summarize(values: pd.Series) -> dict[str, float]:
    values = pd.to_numeric(values, errors="coerce").dropna()
    if values.empty:
        return {"mean": math.nan, "std": math.nan}
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1))}


def evaluate_group(
    features: pd.DataFrame,
    all_feature_cols: list[str],
    selected_cols: list[str],
    args: argparse.Namespace,
    feature_set: str,
) -> tuple[list[dict[str, object]], list[pd.DataFrame]]:
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    k = min(args.select_k, len(selected_cols))
    estimator = svm_linear_pipeline(k, args.c, args.seed)

    for fold in range(1, args.n_folds + 1):
        df = load_fold(
            features,
            all_feature_cols,
            Path(args.splits_dir),
            fold,
            args.view,
            args.plant,
            args.target,
            args.cohort,
        )
        fold_col = f"fold_{fold}"
        train_groups = (
            df[df[fold_col].eq("train")][["group_plot_rep_n", args.target]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        low_cut, high_cut = thresholds(train_groups, args.target, args.mode)
        y_all = label_values(df[args.target].astype(float).to_numpy(), args.mode, low_cut, high_cut)
        train_mask = df[fold_col].eq("train").to_numpy() & (y_all >= 0)
        if train_mask.sum() < 20 or len(np.unique(y_all[train_mask])) < 2:
            continue
        model = clone(estimator)
        model.fit(df.loc[train_mask, selected_cols], y_all[train_mask])

        for split_name in ["train", "val", "test"]:
            mask = df[fold_col].eq(split_name).to_numpy() & (y_all >= 0)
            if mask.sum() == 0 or len(np.unique(y_all[mask])) < 2:
                continue
            x_split = df.loc[mask, selected_cols]
            y_true = y_all[mask]
            y_pred = np.asarray(model.predict(x_split), dtype=int)
            y_score = score_from_estimator(model, x_split)
            rows.append(
                {
                    "feature_set": feature_set,
                    "feature_count": len(selected_cols),
                    "selected_k": k,
                    "fold": fold,
                    "split": split_name,
                    **metrics(y_true, y_pred, y_score),
                }
            )
            if split_name == "test":
                pred_cols = [
                    "sample_id",
                    "image_path",
                    "plot_id",
                    "rep",
                    "nitrogen",
                    "view",
                    "plant",
                    "variety",
                    "group_plot_rep_n",
                ]
                out = df.loc[mask, [col for col in pred_cols if col in df.columns]].copy()
                out["feature_set"] = feature_set
                out["feature_count"] = len(selected_cols)
                out["fold"] = fold
                out["y_value"] = df.loc[mask, args.target].astype(float).to_numpy()
                out["y_true"] = y_true
                out["y_pred"] = y_pred
                out["y_score"] = y_score
                predictions.append(out)

    return rows, predictions


def make_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for (feature_set, feature_count), sub in metrics_df.groupby(["feature_set", "feature_count"]):
        row: dict[str, object] = {"feature_set": feature_set, "feature_count": int(feature_count)}
        for split_name in ["train", "val", "test"]:
            split = sub[sub["split"].eq(split_name)]
            for metric in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "recall_low", "recall_high"]:
                stats = summarize(split[metric])
                for key, value in stats.items():
                    row[f"{split_name}_{metric}_{key}"] = value
        row["train_val_auc_gap"] = row["train_roc_auc_mean"] - row["val_roc_auc_mean"]
        row["train_val_accuracy_gap"] = row["train_accuracy_mean"] - row["val_accuracy_mean"]
        records.append(row)
    out = pd.DataFrame(records)
    return out.sort_values(["test_accuracy_mean", "test_roc_auc_mean"], ascending=[False, False])


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    all_feature_cols = [col for col in features.columns if col.startswith("f_")]
    groups = build_feature_groups(all_feature_cols)

    all_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    group_manifest = {name: {"feature_count": len(cols), "features": cols} for name, cols in groups.items()}

    for feature_set, cols in groups.items():
        print(f"Running {feature_set}: {len(cols)} features")
        rows, preds = evaluate_group(features, all_feature_cols, cols, args, feature_set)
        all_rows.extend(rows)
        prediction_frames.extend(preds)

    metrics_df = pd.DataFrame(all_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    summary = make_summary(metrics_df)

    metrics_df.to_csv(out_dir / "feature_group_ablation_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "feature_group_ablation_test_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "feature_group_ablation_summary.csv", index=False, encoding="utf-8-sig")
    (out_dir / "feature_group_manifest.json").write_text(
        json.dumps(group_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot = summary.sort_values("test_accuracy_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    y = np.arange(len(plot))
    ax.barh(y, plot["test_accuracy_mean"], color="#0B7A53", alpha=0.82, label="Accuracy")
    ax.scatter(plot["test_roc_auc_mean"], y, color="#E47B00", s=42, label="AUC")
    ax.set_yticks(y, plot["feature_set"])
    ax.set_xlim(0.45, max(0.78, float(plot[["test_accuracy_mean", "test_roc_auc_mean"]].max().max()) + 0.04))
    ax.set_xlabel("Mean test metric across fixed 5 folds")
    ax.set_title("NUtE high/low feature-group ablation", fontweight="bold")
    ax.grid(axis="x", color="#D8E7DF")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_group_test_accuracy_auc.png", dpi=220)
    plt.close(fig)

    gap_plot = summary.sort_values("train_val_auc_gap", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    y = np.arange(len(gap_plot))
    ax.barh(y, gap_plot["train_val_auc_gap"], color="#2D6A9F", alpha=0.75)
    ax.axvline(0, color="#23342E", lw=1)
    ax.set_yticks(y, gap_plot["feature_set"])
    ax.set_xlabel("Train - validation AUC gap")
    ax.set_title("Feature groups and overfit tendency", fontweight="bold")
    ax.grid(axis="x", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_group_train_val_auc_gap.png", dpi=220)
    plt.close(fig)

    best = summary.iloc[0]
    payload = {
        "task": "feature group ablation for NUtE high/low screening",
        "target": args.target,
        "mode": args.mode,
        "model_family": f"SelectKBest(k<= {args.select_k}) + linear SVM C={args.c}",
        "best_feature_set": best.to_dict(),
        "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Feature-Group Ablation for NUtE High/Low Screening",
        "",
        "This experiment keeps the classifier family fixed and compares interpretable hand-crafted feature groups.",
        "It is used to explain what image information supports the NUtE high/low screening signal.",
        "",
        f"- Target: `{args.target}`",
        f"- Mode: `{args.mode}`",
        f"- Model family: `SelectKBest(k <= {args.select_k}) + linear SVM C={args.c}`",
        "",
        "## Summary",
        "",
        "| Feature set | Features | Test Acc | Test AUC | Val Acc | Train-Val AUC Gap |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "| {feature_set} | {feature_count:.0f} | {test_accuracy_mean:.3f} | {test_roc_auc_mean:.3f} | {val_accuracy_mean:.3f} | {train_val_auc_gap:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"- The strongest feature set in this fixed-model ablation is `{best['feature_set']}` with test accuracy `{best['test_accuracy_mean']:.3f}` and AUC `{best['test_roc_auc_mean']:.3f}`.",
            "- Feature sets close to the full 701-feature result are useful for biological interpretation; weak feature sets show which signals are insufficient alone.",
            "- The conclusion should focus on signal source, not score chasing.",
            "",
            "## Figures",
            "",
            "- `figures/feature_group_test_accuracy_auc.png`",
            "- `figures/feature_group_train_val_auc_gap.png`",
        ]
    )
    (out_dir / "FEATURE_GROUP_ABLATION_NUTE_611.md").write_text("\n".join(lines), encoding="utf-8")

    print(summary.to_string(index=False))
    print(f"Saved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
