"""FLAML AutoML external-fold probe for true nitrogen level classification."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from flaml import AutoML
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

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


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_flaml_optimization"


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
    parser.add_argument("--k", type=int, default=600)
    parser.add_argument("--time-budget", type=float, default=60.0, help="FLAML seconds per outer fold.")
    parser.add_argument("--internal-cv", type=int, default=3)
    parser.add_argument(
        "--estimator-list",
        default="lgbm,xgboost,rf,extra_tree,lrl1,lrl2",
        help="Comma-separated FLAML estimators.",
    )
    return parser


def parse_estimators(values: str) -> list[str]:
    return [item.strip() for item in values.split(",") if item.strip()]


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)
    y_fit = concentration_to_level(y_reg[fit_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    preprocessor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif, k=min(int(args.k), len(feature_cols)))),
        ]
    )
    X_fit_selected = preprocessor.fit_transform(X_fit, y_fit)
    X_test_selected = preprocessor.transform(X_test)

    automl = AutoML()
    automl.fit(
        X_train=X_fit_selected,
        y_train=y_fit,
        task="classification",
        metric="accuracy",
        eval_method="cv",
        n_splits=int(args.internal_cv),
        time_budget=float(args.time_budget),
        estimator_list=parse_estimators(args.estimator_list),
        seed=int(args.seed + fold),
        n_jobs=1,
        verbose=0,
        retrain_full=True,
    )
    pred_test = np.asarray(automl.predict(X_test_selected), dtype=int).ravel()
    metric_values = metrics(y_test, pred_test)
    row = {
        "fold": fold,
        "model": "flaml_internal_cv",
        "k": int(args.k),
        "time_budget": float(args.time_budget),
        "best_estimator": str(automl.best_estimator),
        "best_config": json.dumps(automl.best_config, ensure_ascii=False),
        "low_threshold": float(thresholds[0]),
        "high_threshold": float(thresholds[1]),
        **{f"test_{key}": value for key, value in metric_values.items()},
    }
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
    confusion_rows = []
    for true_idx in range(3):
        for pred_idx in range(3):
            confusion_rows.append(
                {
                    "fold": fold,
                    "model": "flaml_internal_cv",
                    "true_level": LEVEL_NAMES[true_idx],
                    "pred_level": LEVEL_NAMES[pred_idx],
                    "count": int(cm[true_idx, pred_idx]),
                }
            )
    return row, confusion_rows


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    df = pd.DataFrame(rows)
    return {
        "model": "flaml_internal_cv",
        "test_accuracy": float(df["test_accuracy"].mean()),
        "test_balanced_accuracy": float(df["test_balanced_accuracy"].mean()),
        "test_macro_f1": float(df["test_macro_f1"].mean()),
        "test_accuracy_std": float(df["test_accuracy"].std()),
        "test_balanced_accuracy_std": float(df["test_balanced_accuracy"].std()),
        "test_macro_f1_std": float(df["test_macro_f1"].std()),
        "best_estimators_by_fold": ";".join(df["best_estimator"].astype(str).tolist()),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")

    rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for fold in range(1, int(args.n_folds) + 1):
        print(f"Evaluating FLAML fold {fold}/{args.n_folds} ...", flush=True)
        row, cm_rows = evaluate_fold(df, feature_cols, fold, args)
        rows.append(row)
        confusion_rows.extend(cm_rows)

    fold_df = pd.DataFrame(rows)
    summary = summarize(rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "selected_features": int(min(int(args.k), len(feature_cols))),
        "time_budget_per_fold": float(args.time_budget),
        "internal_cv": int(args.internal_cv),
        "summary": summary,
        "note": "External test folds are held out; FLAML selects inside train+validation by internal CV.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
