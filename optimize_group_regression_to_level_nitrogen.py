"""Regression-to-level experiment for group-level nitrogen classification.

This explores a different route from direct 3-class SVC classification:
fit continuous nitrogen regressors, convert their predictions to low/mid/high
levels using the fold's training thresholds, and ensemble the resulting labels.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsRegressor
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
    hard_vote,
    metrics,
)


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_regression_to_level_optimization"


@dataclass(frozen=True)
class RegressorSpec:
    name: str
    kind: str
    k: int | None = None
    alpha: float | None = None
    c_value: float | None = None
    epsilon: float | None = None
    n_components: int | None = None
    n_neighbors: int | None = None
    n_estimators: int = 180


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
    parser.add_argument(
        "--families",
        default="pls,ridge,svr,knn,trees",
        help="Comma-separated families: pls,ridge,elastic,svr,knn,trees,xgb,lgb.",
    )
    parser.add_argument("--k-values", default="160,320,600,1000")
    parser.add_argument("--pls-components", default="4,8,12,20,32")
    parser.add_argument("--svc-c-values", default="0.5,1.0,2.0,4.0")
    parser.add_argument("--svr-epsilons", default="0.03,0.05")
    parser.add_argument("--tree-estimators", type=int, default=180)
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="accuracy",
    )
    parser.add_argument(
        "--threshold-calibration-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="macro_f1",
        help="Metric used to choose score-space cutpoints on validation regression predictions.",
    )
    parser.add_argument(
        "--threshold-grid-size",
        type=int,
        default=80,
        help="Maximum number of validation score cutpoints to search for calibrated regression candidates.",
    )
    return parser


def parse_int_list(values: str) -> list[int]:
    return [int(item.strip()) for item in values.split(",") if item.strip()]


def parse_float_list(values: str) -> list[float]:
    return [float(item.strip()) for item in values.split(",") if item.strip()]


def regression_specs(args: argparse.Namespace) -> list[RegressorSpec]:
    families = {item.strip() for item in str(args.families).split(",") if item.strip()}
    k_values = parse_int_list(args.k_values)
    specs: list[RegressorSpec] = []
    if "pls" in families:
        for n_components in parse_int_list(args.pls_components):
            specs.append(
                RegressorSpec(
                    name=f"pls_c{n_components}",
                    kind="pls",
                    n_components=n_components,
                )
            )
    if "ridge" in families:
        for k in k_values:
            for alpha in [1.0, 3.0, 10.0, 30.0, 100.0]:
                specs.append(
                    RegressorSpec(
                        name=f"ridge_a{str(alpha).replace('.', 'p')}_f{k}",
                        kind="ridge",
                        k=k,
                        alpha=alpha,
                    )
                )
    if "elastic" in families:
        for k in k_values:
            for alpha in [0.001, 0.003, 0.01]:
                specs.append(
                    RegressorSpec(
                        name=f"elastic_a{str(alpha).replace('.', 'p')}_f{k}",
                        kind="elastic",
                        k=k,
                        alpha=alpha,
                    )
                )
    if "svr" in families:
        for k in k_values:
            for c_value in parse_float_list(args.svc_c_values):
                for epsilon in parse_float_list(args.svr_epsilons):
                    specs.append(
                        RegressorSpec(
                            name=(
                                f"svr_c{str(c_value).replace('.', 'p')}"
                                f"_e{str(epsilon).replace('.', 'p')}_f{k}"
                            ),
                            kind="svr",
                            k=k,
                            c_value=c_value,
                            epsilon=epsilon,
                        )
                    )
    if "knn" in families:
        for k in k_values:
            for n_neighbors in [7, 11, 17, 25]:
                specs.append(
                    RegressorSpec(
                        name=f"knn_n{n_neighbors}_f{k}",
                        kind="knn",
                        k=k,
                        n_neighbors=n_neighbors,
                    )
                )
    if "trees" in families:
        for k in k_values:
            specs.extend(
                [
                    RegressorSpec(name=f"extra_trees_f{k}", kind="extra_trees", k=k, n_estimators=args.tree_estimators),
                    RegressorSpec(name=f"random_forest_f{k}", kind="random_forest", k=k, n_estimators=args.tree_estimators),
                    RegressorSpec(name=f"hgb_f{k}", kind="hgb", k=k, n_estimators=args.tree_estimators),
                ]
            )
    if "xgb" in families:
        for k in k_values:
            specs.append(RegressorSpec(name=f"xgb_f{k}", kind="xgb", k=k, n_estimators=args.tree_estimators))
    if "lgb" in families:
        for k in k_values:
            specs.append(RegressorSpec(name=f"lgb_f{k}", kind="lgb", k=k, n_estimators=args.tree_estimators))
    return specs


def build_regressor(spec: RegressorSpec, n_features: int, seed: int) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if spec.kind == "pls":
        n_components = max(1, min(int(spec.n_components or 8), int(n_features)))
        steps.extend(
            [
                ("scaler", StandardScaler()),
                ("model", PLSRegression(n_components=n_components, scale=False)),
            ]
        )
    else:
        k = max(1, min(int(spec.k or n_features), int(n_features)))
        steps.append(("selector", SelectKBest(score_func=f_regression, k=k)))
        if spec.kind in {"ridge", "elastic", "svr", "knn"}:
            steps.append(("scaler", StandardScaler()))
        if spec.kind == "ridge":
            steps.append(("model", Ridge(alpha=float(spec.alpha or 10.0), random_state=seed)))
        elif spec.kind == "elastic":
            steps.append(
                (
                    "model",
                    ElasticNet(
                        alpha=float(spec.alpha or 0.003),
                        l1_ratio=0.15,
                        max_iter=8000,
                        random_state=seed,
                    ),
                )
            )
        elif spec.kind == "svr":
            steps.append(
                (
                    "model",
                    SVR(
                        C=float(spec.c_value or 1.0),
                        gamma="scale",
                        epsilon=float(spec.epsilon or 0.05),
                    ),
                )
            )
        elif spec.kind == "knn":
            steps.append(
                (
                    "model",
                    KNeighborsRegressor(
                        n_neighbors=int(spec.n_neighbors or 11),
                        weights="distance",
                        p=2,
                    ),
                )
            )
        elif spec.kind == "extra_trees":
            steps.append(
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=int(spec.n_estimators),
                        min_samples_leaf=3,
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=1,
                    ),
                )
            )
        elif spec.kind == "random_forest":
            steps.append(
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=int(spec.n_estimators),
                        min_samples_leaf=3,
                        max_features="sqrt",
                        random_state=seed,
                        n_jobs=1,
                    ),
                )
            )
        elif spec.kind == "hgb":
            steps.append(
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=int(spec.n_estimators),
                        learning_rate=0.035,
                        max_leaf_nodes=15,
                        min_samples_leaf=8,
                        l2_regularization=0.1,
                        random_state=seed,
                    ),
                )
            )
        elif spec.kind == "xgb":
            from xgboost import XGBRegressor

            steps.append(
                (
                    "model",
                    XGBRegressor(
                        n_estimators=int(spec.n_estimators),
                        max_depth=2,
                        learning_rate=0.035,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=5.0,
                        objective="reg:squarederror",
                        random_state=seed,
                        n_jobs=1,
                        verbosity=0,
                    ),
                )
            )
        elif spec.kind == "lgb":
            from lightgbm import LGBMRegressor

            steps.append(
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=int(spec.n_estimators),
                        max_depth=3,
                        learning_rate=0.035,
                        num_leaves=11,
                        min_child_samples=8,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=5.0,
                        random_state=seed,
                        n_jobs=1,
                        verbose=-1,
                    ),
                )
            )
        else:
            raise ValueError(f"Unknown regressor kind: {spec.kind}")
    return Pipeline(steps)


def reg_to_level(pred: np.ndarray, thresholds: tuple[float, float]) -> np.ndarray:
    return concentration_to_level(np.asarray(pred, dtype=float).ravel(), *thresholds).astype(int)


def metric_value_fast(y_true: np.ndarray, y_pred: np.ndarray, metric_name: str) -> float:
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_pred = np.asarray(y_pred, dtype=int).ravel()
    if metric_name == "accuracy":
        return float(np.mean(y_true == y_pred))

    cm = np.zeros((3, 3), dtype=float)
    for true_value, pred_value in zip(y_true, y_pred):
        if 0 <= true_value < 3 and 0 <= pred_value < 3:
            cm[int(true_value), int(pred_value)] += 1.0
    diag = np.diag(cm)
    row_sum = cm.sum(axis=1)
    col_sum = cm.sum(axis=0)
    recall = np.divide(diag, row_sum, out=np.zeros_like(diag), where=row_sum > 0)
    if metric_name == "balanced_accuracy":
        return float(np.mean(recall))

    precision = np.divide(diag, col_sum, out=np.zeros_like(diag), where=col_sum > 0)
    f1 = np.divide(2.0 * precision * recall, precision + recall, out=np.zeros_like(diag), where=(precision + recall) > 0)
    if metric_name == "macro_f1":
        return float(np.mean(f1))
    raise ValueError(f"Unknown metric: {metric_name}")


def score_cut_grid(scores: np.ndarray, max_grid_size: int) -> np.ndarray:
    scores = np.asarray(scores, dtype=float).ravel()
    finite_scores = scores[np.isfinite(scores)]
    if len(finite_scores) == 0:
        return np.asarray([-1.0, 1.0], dtype=float)
    unique_scores = np.unique(finite_scores)
    span = float(unique_scores.max() - unique_scores.min())
    eps = max(1e-9, span * 1e-6)
    if len(unique_scores) <= max(2, int(max_grid_size)):
        if len(unique_scores) == 1:
            inner = unique_scores
        else:
            inner = (unique_scores[:-1] + unique_scores[1:]) / 2.0
    else:
        quantiles = np.linspace(0.01, 0.99, int(max_grid_size))
        inner = np.unique(np.quantile(finite_scores, quantiles))
    grid = np.concatenate(([unique_scores.min() - eps], np.asarray(inner, dtype=float), [unique_scores.max() + eps]))
    return np.unique(grid)


def best_score_thresholds(
    scores: np.ndarray,
    y_true: np.ndarray,
    metric_name: str,
    max_grid_size: int,
) -> tuple[tuple[float, float], float]:
    scores = np.asarray(scores, dtype=float).ravel()
    y_true = np.asarray(y_true, dtype=int).ravel()
    grid = score_cut_grid(scores, max_grid_size)
    if len(grid) < 2:
        threshold = float(grid[0]) if len(grid) else 0.0
        pred = reg_to_level(scores, (threshold, threshold))
        return (threshold, threshold), metric_value_fast(y_true, pred, metric_name)

    best_thresholds = (float(grid[0]), float(grid[-1]))
    best_score = -np.inf
    best_tiebreak = (-np.inf, -np.inf, -np.inf)
    for i, low_cut in enumerate(grid[:-1]):
        for high_cut in grid[i + 1 :]:
            pred = reg_to_level(scores, (float(low_cut), float(high_cut)))
            score = metric_value_fast(y_true, pred, metric_name)
            tiebreak = (
                metric_value_fast(y_true, pred, "macro_f1"),
                metric_value_fast(y_true, pred, "balanced_accuracy"),
                metric_value_fast(y_true, pred, "accuracy"),
            )
            if (score > best_score) or (np.isclose(score, best_score) and tiebreak > best_tiebreak):
                best_score = score
                best_tiebreak = tiebreak
                best_thresholds = (float(low_cut), float(high_cut))
    return best_thresholds, float(best_score)


def weighted_label_vote(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(predictions), dtype=float)
    weights = weights / weights.sum()
    out = np.zeros((len(predictions[0]), 3), dtype=float)
    for pred, weight in zip(predictions, weights):
        pred = np.asarray(pred, dtype=int).ravel()
        out[np.arange(len(pred)), pred] += float(weight)
    return np.argmax(out, axis=1).astype(int)


def weighted_reg_mean(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(predictions), dtype=float)
    weights = weights / weights.sum()
    stacked = np.vstack([np.asarray(pred, dtype=float).ravel() for pred in predictions])
    return np.tensordot(weights, stacked, axes=(0, 0))


def selected_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    top_k = min(int(top_k), len(scores))
    return np.argsort(scores)[::-1][:top_k]


def regression_score_candidates(
    reg_predictions: list[np.ndarray],
    val_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    score_candidates: dict[str, np.ndarray] = {
        "mean_reg_all": np.mean(np.vstack(reg_predictions), axis=0),
        "weighted_reg_all": weighted_reg_mean(reg_predictions, np.maximum(0.0, val_scores - 1.0 / 3.0)),
    }
    for top_k in [3, 5, 7, 9, 13]:
        if len(reg_predictions) < top_k:
            continue
        idx = selected_indices(val_scores, top_k)
        weights = np.maximum(0.0, val_scores[idx] - 1.0 / 3.0)
        score_candidates[f"mean_reg_val_top{top_k}"] = np.mean(
            np.vstack([reg_predictions[i] for i in idx]),
            axis=0,
        )
        score_candidates[f"weighted_reg_val_top{top_k}"] = weighted_reg_mean(
            [reg_predictions[i] for i in idx],
            weights,
        )
    return score_candidates


def calibrated_candidate_predictions(
    val_reg_predictions: list[np.ndarray],
    test_reg_predictions: list[np.ndarray],
    val_scores: np.ndarray,
    y_val: np.ndarray,
    calibration_metric: str,
    grid_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, tuple[float, float]]]:
    val_score_candidates = regression_score_candidates(val_reg_predictions, val_scores)
    test_score_candidates = regression_score_candidates(test_reg_predictions, val_scores)
    val_out: dict[str, np.ndarray] = {}
    test_out: dict[str, np.ndarray] = {}
    threshold_out: dict[str, tuple[float, float]] = {}
    metric_label = calibration_metric.replace("_", "")
    for base_name, val_score in val_score_candidates.items():
        thresholds, _ = best_score_thresholds(val_score, y_val, calibration_metric, grid_size)
        name = f"calib_{metric_label}_{base_name}"
        val_out[name] = reg_to_level(val_score, thresholds)
        test_out[name] = reg_to_level(test_score_candidates[base_name], thresholds)
        threshold_out[name] = thresholds
    return val_out, test_out, threshold_out


def candidate_predictions(
    level_predictions: list[np.ndarray],
    reg_predictions: list[np.ndarray],
    val_scores: np.ndarray,
    thresholds: tuple[float, float],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "hard_all": hard_vote(level_predictions),
        "weighted_label_all": weighted_label_vote(level_predictions, np.maximum(0.0, val_scores - 1.0 / 3.0)),
        "mean_reg_all": reg_to_level(np.mean(np.vstack(reg_predictions), axis=0), thresholds),
        "weighted_reg_all": reg_to_level(
            weighted_reg_mean(reg_predictions, np.maximum(0.0, val_scores - 1.0 / 3.0)),
            thresholds,
        ),
    }
    for top_k in [3, 5, 7, 9, 13]:
        if len(level_predictions) < top_k:
            continue
        idx = selected_indices(val_scores, top_k)
        out[f"hard_val_top{top_k}"] = hard_vote([level_predictions[i] for i in idx])
        weights = np.maximum(0.0, val_scores[idx] - 1.0 / 3.0)
        out[f"weighted_label_val_top{top_k}"] = weighted_label_vote([level_predictions[i] for i in idx], weights)
        out[f"mean_reg_val_top{top_k}"] = reg_to_level(
            np.mean(np.vstack([reg_predictions[i] for i in idx]), axis=0),
            thresholds,
        )
        out[f"weighted_reg_val_top{top_k}"] = reg_to_level(
            weighted_reg_mean([reg_predictions[i] for i in idx], weights),
            thresholds,
        )
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    specs: list[RegressorSpec],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)
    y_val = concentration_to_level(y_reg[val_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)

    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    val_level_preds: list[np.ndarray] = []
    val_reg_preds: list[np.ndarray] = []
    test_level_preds: list[np.ndarray] = []
    test_reg_preds: list[np.ndarray] = []
    member_rows: list[dict[str, object]] = []
    for spec_idx, spec in enumerate(specs):
        seed = int(args.seed) + fold * 10000 + spec_idx
        model = build_regressor(spec, len(feature_cols), seed)
        model.fit(X_train, y_reg[train_idx])
        pred_val_reg = np.asarray(model.predict(X_val), dtype=float).ravel()
        pred_val_level = reg_to_level(pred_val_reg, thresholds)
        val_reg_preds.append(pred_val_reg)
        val_level_preds.append(pred_val_level)

        refit = clone(model)
        refit.fit(X_fit, y_reg[fit_idx])
        pred_test_reg = np.asarray(refit.predict(X_test), dtype=float).ravel()
        pred_test_level = reg_to_level(pred_test_reg, thresholds)
        test_reg_preds.append(pred_test_reg)
        test_level_preds.append(pred_test_level)
        member_rows.append(
            {
                "fold": fold,
                "model": f"member_{spec.name}",
                "member": spec.name,
                **{f"val_{key}": value for key, value in metrics(y_val, pred_val_level).items()},
                **{f"test_{key}": value for key, value in metrics(y_test, pred_test_level).items()},
            }
        )

    val_scores = np.asarray([metrics(y_val, pred)[args.selection_metric] for pred in val_level_preds], dtype=float)
    val_candidates = candidate_predictions(val_level_preds, val_reg_preds, val_scores, thresholds)
    test_candidates = candidate_predictions(test_level_preds, test_reg_preds, val_scores, thresholds)
    calibrated_val, calibrated_test, calibrated_thresholds = calibrated_candidate_predictions(
        val_reg_preds,
        test_reg_preds,
        val_scores,
        y_val,
        args.threshold_calibration_metric,
        int(args.threshold_grid_size),
    )
    val_candidates.update(calibrated_val)
    test_candidates.update(calibrated_test)

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    test_groups = df.iloc[test_idx]["group_plot_rep_n"].tolist()
    y_reg_test = y_reg[test_idx]
    for model_name, pred_val in val_candidates.items():
        pred_test = test_candidates[model_name]
        fold_rows.append(
            {
                "fold": fold,
                "model": model_name,
                "low_threshold": float(thresholds[0]),
                "high_threshold": float(thresholds[1]),
                "score_low_threshold": (
                    float(calibrated_thresholds[model_name][0]) if model_name in calibrated_thresholds else np.nan
                ),
                "score_high_threshold": (
                    float(calibrated_thresholds[model_name][1]) if model_name in calibrated_thresholds else np.nan
                ),
                "threshold_method": (
                    f"val_score_calibrated_{args.threshold_calibration_metric}"
                    if model_name in calibrated_thresholds
                    else "train_target_tertile"
                ),
                **{f"val_{key}": value for key, value in metrics(y_val, pred_val).items()},
                **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
            }
        )
        cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
        for true_idx in range(3):
            for pred_idx in range(3):
                confusion_rows.append(
                    {
                        "fold": fold,
                        "model": model_name,
                        "true_level": LEVEL_NAMES[true_idx],
                        "pred_level": LEVEL_NAMES[pred_idx],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
        for group, y_reg_value, y_true_value, y_pred_value in zip(test_groups, y_reg_test, y_test, pred_test):
            prediction_rows.append(
                {
                    "fold": fold,
                    "model": model_name,
                    "group_plot_rep_n": group,
                    "target": float(y_reg_value),
                    "true_level": int(y_true_value),
                    "pred_level": int(y_pred_value),
                }
            )
    return fold_rows, confusion_rows, prediction_rows + member_rows


def summarize(fold_rows: list[dict[str, object]], selection_metric: str) -> pd.DataFrame:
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


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")
    specs = regression_specs(args)
    if not specs:
        raise ValueError("No regression specs selected.")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in range(1, int(args.n_folds) + 1):
        print(f"Evaluating regression-to-level fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows, pred_rows = evaluate_fold(df, feature_cols, specs, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)
        prediction_rows.extend(pred_rows)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows, args.selection_metric).reset_index(drop=True)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions_and_member_rows.csv", index=False, encoding="utf-8-sig")

    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "member_count": int(len(specs)),
        "families": args.families,
        "selection_metric": args.selection_metric,
        "threshold_calibration_metric": args.threshold_calibration_metric,
        "threshold_grid_size": int(args.threshold_grid_size),
        "best_by_validation": summary.iloc[0].to_dict(),
        "best_observed_test": summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict(),
        "strict_selection_note": "Use best_by_validation for validation-selected reporting. best_observed_test is exploratory.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "predictions_csv": str(output_dir / "predictions_and_member_rows.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nRegression-to-level summary:")
    print(
        summary[
            [
                "model",
                "val_accuracy",
                "val_macro_f1",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
            ]
        ].to_string(index=False)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
