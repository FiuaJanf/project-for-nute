"""AutoGluon tabular baseline for group-level nitrogen level classification."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import concentration_to_level, thresholds_from_train
from optimize_group_ensemble_nitrogen_levels import (
    DEFAULT_ENHANCED_FEATURES,
    DEFAULT_GROUP_FEATURES,
    DEFAULT_SPLIT_META,
    DEFAULT_SPLITS_DIR,
    LEVEL_NAMES,
    build_enriched_group_features,
    metrics,
)


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_autogluon_t052"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features", default=DEFAULT_GROUP_FEATURES)
    parser.add_argument("--enhanced-features", default=DEFAULT_ENHANCED_FEATURES)
    parser.add_argument("--unet-features", default=None)
    parser.add_argument(
        "--unet-feature-mode",
        choices=["unet_only", "unet_delta", "all"],
        default="unet_only",
    )
    parser.add_argument(
        "--unet-merge-mode",
        choices=["single", "view_plant", "group_stats", "view_plant_stats"],
        default="single",
    )
    parser.add_argument("--feature-groups", default="all")
    parser.add_argument("--split-meta", default=DEFAULT_SPLIT_META)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--time-limit", type=int, default=120, help="AutoGluon time limit per fold in seconds.")
    parser.add_argument(
        "--presets",
        default="medium_quality",
        help="AutoGluon presets. Use medium_quality/high_quality/best_quality if available.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="accuracy",
    )
    parser.add_argument(
        "--keep-models",
        action="store_true",
        help="Keep AutoGluon model directories. By default they are retained inside output-dir.",
    )
    return parser


def ag_hyperparameters() -> dict[str, object]:
    # Keep this mostly classical: tree/linear/KNN models tend to be strongest
    # for this small high-dimensional tabular dataset, and optional packages
    # are skipped by AutoGluon if unavailable.
    return {
        "GBM": [
            {"extra_trees": True, "ag_args": {"name_suffix": "XT"}},
            {},
        ],
        "CAT": {},
        "XGB": {},
        "RF": [
            {"criterion": "gini", "ag_args": {"name_suffix": "Gini"}},
            {"criterion": "entropy", "ag_args": {"name_suffix": "Entr"}},
        ],
        "XT": [
            {"criterion": "gini", "ag_args": {"name_suffix": "Gini"}},
            {"criterion": "entropy", "ag_args": {"name_suffix": "Entr"}},
        ],
        "KNN": [
            {"weights": "uniform", "ag_args": {"name_suffix": "Unif"}},
            {"weights": "distance", "ag_args": {"name_suffix": "Dist"}},
        ],
        "LR": {},
    }


def label_frame(df: pd.DataFrame, idx: np.ndarray, feature_cols: list[str], y_levels: np.ndarray) -> pd.DataFrame:
    out = df.iloc[idx][feature_cols].copy()
    out["level"] = np.asarray(y_levels, dtype=int)
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    from autogluon.tabular import TabularPredictor

    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)
    y_train = concentration_to_level(y_reg[train_idx], *thresholds)
    y_val = concentration_to_level(y_reg[val_idx], *thresholds)
    y_fit = concentration_to_level(y_reg[fit_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)

    train_data = label_frame(df, train_idx, feature_cols, y_train)
    val_data = label_frame(df, val_idx, feature_cols, y_val)
    fit_data = label_frame(df, fit_idx, feature_cols, y_fit)
    test_data = df.iloc[test_idx][feature_cols].copy()

    fold_dir = Path(args.output_dir) / f"ag_fold_{fold}"
    if fold_dir.exists():
        shutil.rmtree(fold_dir)
    predictor = TabularPredictor(
        label="level",
        problem_type="multiclass",
        eval_metric="accuracy",
        path=str(fold_dir),
        verbosity=2,
    )
    predictor.fit(
        train_data=train_data,
        tuning_data=val_data,
        presets=args.presets,
        time_limit=int(args.time_limit),
        hyperparameters=ag_hyperparameters(),
        num_bag_folds=None,
        num_stack_levels=0,
    )
    best_model = predictor.model_best
    pred_val = np.asarray(predictor.predict(val_data.drop(columns=["level"]), model=best_model), dtype=int)
    val_row = metrics(y_val, pred_val)

    refit_model = None
    pred_test: np.ndarray
    try:
        refit_map = predictor.refit_full(model=best_model)
        refit_model = refit_map.get(best_model, None) if isinstance(refit_map, dict) else None
        model_for_test = refit_model or best_model
        pred_test = np.asarray(predictor.predict(test_data, model=model_for_test), dtype=int)
    except Exception as exc:
        print(f"Fold {fold}: refit_full failed ({exc}); fitting a fresh train+val AutoGluon model.", flush=True)
        full_dir = Path(args.output_dir) / f"ag_fold_{fold}_full"
        if full_dir.exists():
            shutil.rmtree(full_dir)
        full_predictor = TabularPredictor(
            label="level",
            problem_type="multiclass",
            eval_metric="accuracy",
            path=str(full_dir),
            verbosity=1,
        )
        full_predictor.fit(
            train_data=fit_data,
            presets=args.presets,
            time_limit=max(30, int(args.time_limit)),
            hyperparameters=ag_hyperparameters(),
            num_bag_folds=None,
            num_stack_levels=0,
        )
        best_full = full_predictor.model_best
        refit_model = f"fresh_full:{best_full}"
        pred_test = np.asarray(full_predictor.predict(test_data, model=best_full), dtype=int)

    fold_rows = [
        {
            "fold": fold,
            "model": "autogluon_best_refit_full",
            "best_model": best_model,
            "refit_model": refit_model or best_model,
            "low_threshold": float(thresholds[0]),
            "high_threshold": float(thresholds[1]),
            **{f"val_{key}": value for key, value in val_row.items()},
            **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
        }
    ]

    confusion_rows: list[dict[str, object]] = []
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
    for true_idx in range(3):
        for pred_idx in range(3):
            confusion_rows.append(
                {
                    "fold": fold,
                    "model": "autogluon_best_refit_full",
                    "true_level": LEVEL_NAMES[true_idx],
                    "pred_level": LEVEL_NAMES[pred_idx],
                    "count": int(cm[true_idx, pred_idx]),
                }
            )

    prediction_rows: list[dict[str, object]] = []
    test_groups = df.iloc[test_idx]["group_plot_rep_n"].tolist()
    y_reg_test = y_reg[test_idx]
    for group, y_reg_value, y_true_value, y_pred_value in zip(test_groups, y_reg_test, y_test, pred_test):
        prediction_rows.append(
            {
                "fold": fold,
                "model": "autogluon_best_refit_full",
                "group_plot_rep_n": group,
                "target": float(y_reg_value),
                "true_level": int(y_true_value),
                "pred_level": int(y_pred_value),
            }
        )
    return fold_rows, confusion_rows, prediction_rows


def summarize(fold_rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(fold_rows)
    means = (
        df.groupby("model", as_index=False)[
            [
                "val_accuracy",
                "val_balanced_accuracy",
                "val_macro_f1",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
            ]
        ]
        .mean()
    )
    stds = (
        df.groupby("model", as_index=False)[["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]]
        .std()
        .rename(
            columns={
                "test_accuracy": "test_accuracy_std",
                "test_balanced_accuracy": "test_balanced_accuracy_std",
                "test_macro_f1": "test_macro_f1_std",
            }
        )
    )
    return means.merge(stds, on="model", how="left").sort_values(
        ["val_accuracy", "test_accuracy"], ascending=False
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in range(1, int(args.n_folds) + 1):
        print(f"Evaluating AutoGluon fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows, pred_rows = evaluate_fold(df, feature_cols, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)
        prediction_rows.extend(pred_rows)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows).reset_index(drop=True)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "time_limit_per_fold": int(args.time_limit),
        "presets": args.presets,
        "best_by_validation": summary.iloc[0].to_dict(),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "predictions_csv": str(output_dir / "predictions.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nAutoGluon summary:")
    print(summary.to_string(index=False))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
