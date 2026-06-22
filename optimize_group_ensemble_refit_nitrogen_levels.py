"""Refit-after-validation experiment for group-level true nitrogen classification.

The previous group ensemble selected model members with validation data but
evaluated test predictions from train-only fits. This script keeps the same
fixed grouped split and validation-only selection rule, then refits each
candidate ensemble on train+validation before predicting the held-out test set.

This is a stricter deployment-style estimate: validation still decides the
configuration, while the final fold model uses all non-test data.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import concentration_to_level, thresholds_from_train
from optimize_group_ensemble_nitrogen_levels import (
    DEFAULT_ENHANCED_FEATURES,
    DEFAULT_GROUP_FEATURES,
    DEFAULT_SPLIT_META,
    DEFAULT_SPLITS_DIR,
    LEVEL_NAMES,
    build_enriched_group_features,
    build_member,
    hard_vote,
    member_specs,
    metrics,
    normalized_member_scores,
    soft_decision_vote,
)


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_ensemble_refit_optimization"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features", default=DEFAULT_GROUP_FEATURES)
    parser.add_argument("--enhanced-features", default=DEFAULT_ENHANCED_FEATURES)
    parser.add_argument(
        "--unet-features",
        default=None,
        help="Optional R3/PL1 threshold_unet feature CSV to merge as extra single-view features.",
    )
    parser.add_argument(
        "--unet-feature-mode",
        choices=["unet_only", "unet_delta", "all"],
        default="unet_only",
        help=(
            "Use only f_unet_* columns, f_unet_* plus f_udelta_* differences, "
            "or all f_* columns from --unet-features."
        ),
    )
    parser.add_argument(
        "--unet-merge-mode",
        choices=["single", "view_plant", "group_stats", "view_plant_stats"],
        default="single",
        help=(
            "How to merge --unet-features into group rows. single keeps the original "
            "R3/PL1-style first image per group; view_plant keeps separate view/plant blocks; "
            "group_stats aggregates all images per group; view_plant_stats does both."
        ),
    )
    parser.add_argument(
        "--feature-groups",
        default="all",
        help=(
            "Comma-separated feature groups to keep: raw,cross,enhanced,unet,all. "
            "Default all keeps the original behavior."
        ),
    )
    parser.add_argument("--split-meta", default=DEFAULT_SPLIT_META)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--svc-c-values",
        default="0.5,1.0,2.0",
        help="Comma-separated SVC C values for ensemble members.",
    )
    parser.add_argument(
        "--svc-k-values",
        default="160,320,600,1000,1400",
        help="Comma-separated SelectKBest feature counts for ensemble members.",
    )
    parser.add_argument(
        "--svc-gamma-values",
        default="scale",
        help="Comma-separated SVC gamma values. Use scale, auto, or numeric values.",
    )
    parser.add_argument(
        "--svc-member-types",
        choices=["regular", "ordinal", "both"],
        default="regular",
        help="Use ordinary multiclass SVC members, ordinal cumulative SVC members, or both.",
    )
    parser.add_argument(
        "--member-family",
        choices=["svc", "tree", "mixed"],
        default="svc",
        help="Candidate member pool: original SVC only, tree models only, or both.",
    )
    parser.add_argument(
        "--tree-models",
        default="extra_trees,random_forest,gb_depth1,gb_depth2,hist_gradient_boosting",
        help="Comma-separated tree/boosting models used when --member-family is tree or mixed.",
    )
    parser.add_argument(
        "--tree-k-values",
        default="320,600,1000",
        help="Comma-separated SelectKBest feature counts for tree/boosting members.",
    )
    parser.add_argument(
        "--tree-estimators",
        type=int,
        default=240,
        help="Number of estimators for RandomForest/ExtraTrees/GradientBoosting members.",
    )
    parser.add_argument(
        "--random-subspace-count",
        type=int,
        default=0,
        help="Add this many random-subspace SVC members per C and random-subspace k value.",
    )
    parser.add_argument(
        "--random-subspace-k-values",
        default="600,1000",
        help="Comma-separated feature counts for optional random-subspace SVC members.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="macro_f1",
        help="Validation metric used to select the reportable ensemble row.",
    )
    parser.add_argument(
        "--regression-meta",
        choices=["none", "basic"],
        default="none",
        help="Add out-of-fold continuous nitrogen regression predictions as meta features.",
    )
    parser.add_argument(
        "--regression-meta-k",
        type=int,
        default=600,
        help="SelectKBest feature count for regression meta models.",
    )
    parser.add_argument(
        "--regression-meta-folds",
        type=int,
        default=5,
        help="Inner folds for out-of-fold regression meta features.",
    )
    return parser


def normalized_decision(model, X, val_scale: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    return normalized_member_scores(model, X, val_scale)


def weighted_soft_vote(scores: list[np.ndarray], weights: np.ndarray, selected: list[int] | None = None) -> np.ndarray:
    if selected is None:
        selected = list(range(len(scores)))
    selected_weights = weights[selected].astype(float)
    if selected_weights.sum() <= 0:
        selected_weights = np.ones(len(selected), dtype=float)
    selected_weights = selected_weights / selected_weights.sum()
    stacked = np.stack([scores[idx] for idx in selected], axis=0)
    return np.argmax(np.tensordot(selected_weights, stacked, axes=(0, 0)), axis=1).astype(int)


def build_regression_meta_model(kind: str, k: int, n_features: int, seed: int) -> Pipeline:
    k = max(1, min(int(k), int(n_features)))
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("selector", SelectKBest(score_func=f_regression, k=k)),
    ]
    if kind == "ridge":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0, random_state=seed)),
            ]
        )
    elif kind == "svr":
        steps.extend(
            [
                ("scaler", StandardScaler()),
                ("model", SVR(C=1.0, gamma="scale", epsilon=0.05)),
            ]
        )
    elif kind == "extra_trees":
        steps.append(
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=180,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "random_forest":
        steps.append(
            (
                "model",
                RandomForestRegressor(
                    n_estimators=160,
                    min_samples_leaf=3,
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "hist_gradient_boosting":
        steps.append(
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=140,
                    learning_rate=0.045,
                    max_leaf_nodes=15,
                    min_samples_leaf=10,
                    l2_regularization=0.1,
                    random_state=seed,
                ),
            )
        )
    else:
        raise ValueError(f"Unknown regression meta model: {kind}")
    return Pipeline(steps)


def regression_meta_model_names() -> list[str]:
    return ["ridge", "svr", "extra_trees", "random_forest", "hist_gradient_boosting"]


def append_regression_meta(
    X_base: pd.DataFrame,
    predictions: np.ndarray,
    prefix: str = "REGMETA",
) -> pd.DataFrame:
    names = [f"{prefix}__{name}" for name in regression_meta_model_names()]
    meta = pd.DataFrame(predictions, columns=names)
    meta[f"{prefix}__mean"] = meta[names].mean(axis=1)
    meta[f"{prefix}__std"] = meta[names].std(axis=1)
    meta[f"{prefix}__min"] = meta[names].min(axis=1)
    meta[f"{prefix}__max"] = meta[names].max(axis=1)
    return pd.concat([X_base.reset_index(drop=True), meta.reset_index(drop=True)], axis=1)


def make_regression_meta_features(
    X_train: pd.DataFrame,
    y_train_reg: np.ndarray,
    X_target: pd.DataFrame,
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    model_names = regression_meta_model_names()
    train_meta = np.zeros((len(X_train), len(model_names)), dtype=float)
    target_meta = np.zeros((len(X_target), len(model_names)), dtype=float)
    n_splits = max(2, min(int(args.regression_meta_folds), len(X_train)))
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for model_idx, model_name in enumerate(model_names):
        for inner_idx, (inner_train_idx, inner_holdout_idx) in enumerate(kfold.split(X_train)):
            model = build_regression_meta_model(
                model_name,
                int(args.regression_meta_k),
                X_train.shape[1],
                seed + model_idx * 1000 + inner_idx,
            )
            model.fit(X_train.iloc[inner_train_idx], y_train_reg[inner_train_idx])
            train_meta[inner_holdout_idx, model_idx] = model.predict(X_train.iloc[inner_holdout_idx])
        full_model = build_regression_meta_model(
            model_name,
            int(args.regression_meta_k),
            X_train.shape[1],
            seed + model_idx * 1000 + 999,
        )
        full_model.fit(X_train, y_train_reg)
        target_meta[:, model_idx] = full_model.predict(X_target)
    return train_meta, target_meta


def maybe_add_regression_meta(
    X_train: pd.DataFrame,
    y_train_reg: np.ndarray,
    X_target: pd.DataFrame,
    args: argparse.Namespace,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if getattr(args, "regression_meta", "none") == "none":
        return X_train, X_target
    train_meta, target_meta = make_regression_meta_features(X_train, y_train_reg, X_target, args, seed)
    return append_regression_meta(X_train, train_meta), append_regression_meta(X_target, target_meta)


def ensemble_predictions(
    val_predictions: list[np.ndarray],
    val_scores: list[np.ndarray],
    member_val_f1: list[tuple[float, int, str]],
    member_weights: np.ndarray,
) -> dict[str, np.ndarray]:
    member_val_f1 = sorted(member_val_f1, reverse=True)
    out = {
        "soft_all": soft_decision_vote(val_scores),
        "weighted_all": weighted_soft_vote(val_scores, member_weights),
        "hard_all": hard_vote(val_predictions),
    }
    for top_n in [3, 5, 7, 9, 11, 13]:
        selected = [idx for _, idx, _ in member_val_f1[:top_n]]
        out[f"soft_val_top{top_n}"] = soft_decision_vote(val_scores, selected)
        out[f"weighted_val_top{top_n}"] = weighted_soft_vote(val_scores, member_weights, selected)
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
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
    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    y_train_reg = y_reg[train_idx]

    val_predictions: list[np.ndarray] = []
    val_scores: list[np.ndarray] = []
    member_val_f1: list[tuple[float, int, str]] = []
    val_weights: list[float] = []

    X_train, X_val = maybe_add_regression_meta(
        X_train,
        y_train_reg,
        X_val,
        args,
        args.seed + fold * 500,
    )

    specs = member_specs(args)
    for idx, spec in enumerate(specs):
        model = build_member(spec, X_train.shape[1], args.seed + fold * 100 + idx)
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        pred_val = fitted.predict(X_val)
        val_predictions.append(pred_val)
        val_metric = metrics(y_val, pred_val)[args.selection_metric]
        member_val_f1.append((val_metric, idx, str(spec["name"])))
        val_weights.append(max(0.0, val_metric - 1.0 / 3.0))
        val_decision, val_scale = normalized_decision(fitted, X_val)
        del val_scale
        val_scores.append(val_decision)

    weights = np.asarray(val_weights, dtype=float)
    val_ensemble_preds = ensemble_predictions(val_predictions, val_scores, member_val_f1, weights)
    ranked_members = sorted(member_val_f1, reverse=True)
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]
    X_fit, X_test = maybe_add_regression_meta(
        X_fit,
        y_reg[fit_idx],
        X_test,
        args,
        args.seed + 5000 + fold * 500,
    )
    refit_predictions: list[np.ndarray] = []
    refit_scores: list[np.ndarray] = []
    for idx, spec in enumerate(specs):
        model = build_member(spec, X_fit.shape[1], args.seed + 9000 + fold * 100 + idx)
        fitted = clone(model)
        fitted.fit(X_fit, y_fit)
        refit_predictions.append(fitted.predict(X_test))
        fit_score, fit_scale = normalized_decision(fitted, X_fit)
        del fit_score
        test_score, _ = normalized_decision(fitted, X_test, fit_scale)
        refit_scores.append(test_score)

    refit_ensemble_preds = {
        "soft_all": soft_decision_vote(refit_scores),
        "weighted_all": weighted_soft_vote(refit_scores, weights),
        "hard_all": hard_vote(refit_predictions),
    }
    for top_n in [3, 5, 7, 9, 11, 13]:
        selected = [idx for _, idx, _ in ranked_members[:top_n]]
        refit_ensemble_preds[f"soft_val_top{top_n}"] = soft_decision_vote(refit_scores, selected)
        refit_ensemble_preds[f"weighted_val_top{top_n}"] = weighted_soft_vote(refit_scores, weights, selected)

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    for name, pred_val in val_ensemble_preds.items():
        pred_test = refit_ensemble_preds[name]
        row = {
            "fold": fold,
            "model": name,
            "refit": True,
            "low_threshold": float(thresholds[0]),
            "high_threshold": float(thresholds[1]),
            **{f"val_{key}": value for key, value in metrics(y_val, pred_val).items()},
            **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
        }
        fold_rows.append(row)
        cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
        for true_idx in range(3):
            for pred_idx in range(3):
                confusion_rows.append(
                    {
                        "fold": fold,
                        "model": name,
                        "true_level": LEVEL_NAMES[true_idx],
                        "pred_level": LEVEL_NAMES[pred_idx],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
    return fold_rows, confusion_rows


def summarize(fold_rows: list[dict[str, object]], selection_metric: str = "macro_f1") -> pd.DataFrame:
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
    val_metric = f"val_{selection_metric}"
    test_metric = f"test_{selection_metric}"
    return means.merge(stds, on="model", how="left").sort_values(
        [val_metric, test_metric], ascending=False
    )


def fit_final_bundle(df: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> dict[str, object]:
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg, threshold_args)
    y = concentration_to_level(y_reg, *thresholds)
    X = df[feature_cols]
    entries = []
    for idx, spec in enumerate(member_specs(args)):
        model = build_member(spec, len(feature_cols), args.seed + 12000 + idx)
        model.fit(X, y)
        entries.append({"spec": spec, "model": model})
    return {
        "entries": entries,
        "feature_cols": feature_cols,
        "thresholds": [float(thresholds[0]), float(thresholds[1])],
        "target_column": "Leaf nitrogen concentration",
        "label_mode": "quantile_group_ensemble_refit",
        "class_names": LEVEL_NAMES,
        "prediction_rule": "Average normalized member scores across all refit ensemble members.",
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for fold in range(1, args.n_folds + 1):
        print(f"Evaluating refit fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows = evaluate_fold(df, feature_cols, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)

    fold_df = pd.DataFrame(fold_rows)
    selection_metric = str(getattr(args, "selection_metric", "macro_f1"))
    summary = summarize(fold_rows, selection_metric).reset_index(drop=True)
    confusion = pd.DataFrame(confusion_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    model_bundle_path: str | None = None
    if getattr(args, "regression_meta", "none") == "none":
        final_bundle = fit_final_bundle(df, feature_cols, args)
        model_bundle_path = str(output_dir / "final_group_refit_ensemble_bundle.joblib")
        joblib.dump(final_bundle, model_bundle_path)

    best_by_validation = summary.iloc[0].to_dict()
    best_observed_test = summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict()
    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "effective_features": int(len(feature_cols) + (9 if getattr(args, "regression_meta", "none") != "none" else 0)),
        "member_count": int(len(member_specs(args))),
        "selection_metric": selection_metric,
        "regression_meta": str(getattr(args, "regression_meta", "none")),
        "best_by_validation": best_by_validation,
        "best_observed_test": best_observed_test,
        "strict_selection_note": f"Use best_by_validation for the fair model-selection number. It is selected by validation {selection_metric}. Test predictions are refit on train+validation after validation-only selection.",
        "best_observed_note": "best_observed_test is exploratory among predefined refit ensembles.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "feature_csv": str(output_dir / "enriched_group_features.csv"),
        "model_bundle": model_bundle_path,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRefit group ensemble summary:")
    print(
        summary[
            [
                "model",
                "val_macro_f1",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
