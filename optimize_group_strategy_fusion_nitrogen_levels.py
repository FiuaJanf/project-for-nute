"""Fuse several strong fixed hard-vote strategies for nitrogen level classification."""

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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier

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
)
from optimize_group_ensemble_refit_nitrogen_levels import maybe_add_regression_meta


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_strategy_fusion_optimization"


@dataclass(frozen=True)
class Strategy:
    name: str
    svc_c_values: str
    svc_k_values: str
    member_family: str = "svc"
    tree_models: str = "extra_trees,random_forest,gb_depth1,gb_depth2,hist_gradient_boosting"
    tree_k_values: str = "320,600,1000"
    tree_estimators: int = 180
    regression_meta: str = "none"
    regression_meta_k: int = 300
    regression_meta_folds: int = 3


@dataclass
class StrategyOutput:
    hard: np.ndarray
    soft_mean_scores: np.ndarray
    soft_weighted_scores: np.ndarray
    member_weights: np.ndarray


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
        "--strategies",
        default="cwide,kmid2,regmeta_small9",
        help="Comma-separated strategies: cwide,kmid2,kcombo,regmeta_small9,mixed_xgb_lgb.",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="accuracy",
    )
    parser.add_argument(
        "--report-selection-scope",
        choices=["all", "fixed_fusions", "low_to_medium_fixed_fusions", "fixed_fusions_and_strategies"],
        default="all",
        help=(
            "Rows allowed to define best_by_validation in run_summary. "
            "fixed_fusions excludes validation-fit meta/pattern learners and individual strategies."
        ),
    )
    return parser


def available_strategies() -> dict[str, Strategy]:
    cwide_c = "0.25,0.5,0.75,1.0,1.5,2.0,3.0"
    return {
        "cwide": Strategy(
            name="cwide_hard",
            svc_c_values=cwide_c,
            svc_k_values="160,320,600,1000,1400",
        ),
        "kmid2": Strategy(
            name="kmid2_hard",
            svc_c_values=cwide_c,
            svc_k_values="120,160,240,320,480,600,800",
        ),
        "kcombo": Strategy(
            name="kcombo_hard",
            svc_c_values=cwide_c,
            svc_k_values="120,160,240,320,480,600,800,1000,1400",
        ),
        "regmeta_small9": Strategy(
            name="regmeta_small9_hard",
            svc_c_values="0.25,0.5,0.75",
            svc_k_values="160,320,480",
            regression_meta="basic",
            regression_meta_k=300,
            regression_meta_folds=3,
        ),
        "regmeta_small9_k600": Strategy(
            name="regmeta_small9_k600_hard",
            svc_c_values="0.25,0.5,0.75",
            svc_k_values="160,320,480",
            regression_meta="basic",
            regression_meta_k=600,
            regression_meta_folds=3,
        ),
        "regmeta_mid9_k600": Strategy(
            name="regmeta_mid9_k600_hard",
            svc_c_values="0.25,0.5,0.75",
            svc_k_values="240,320,480",
            regression_meta="basic",
            regression_meta_k=600,
            regression_meta_folds=3,
        ),
        "mixed_xgb_lgb": Strategy(
            name="mixed_xgb_lgb_hard",
            svc_c_values=cwide_c,
            svc_k_values="160,320,600,1000,1400",
            member_family="mixed",
            tree_models="xgb_shallow,lgb_shallow",
            tree_k_values="160,320,600,1000,1400,2000",
            tree_estimators=180,
        ),
    }


def strategy_namespace(strategy: Strategy, base_args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        svc_c_values=strategy.svc_c_values,
        svc_k_values=strategy.svc_k_values,
        svc_gamma_values="scale",
        svc_member_types="regular",
        member_family=strategy.member_family,
        tree_models=strategy.tree_models,
        tree_k_values=strategy.tree_k_values,
        tree_estimators=strategy.tree_estimators,
        random_subspace_count=0,
        random_subspace_k_values="600,1000",
        selection_metric=base_args.selection_metric,
        regression_meta=strategy.regression_meta,
        regression_meta_k=strategy.regression_meta_k,
        regression_meta_folds=strategy.regression_meta_folds,
        seed=base_args.seed,
    )


def weighted_label_vote(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    if len(predictions) == 1:
        return np.asarray(predictions[0], dtype=int).ravel()
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(predictions), dtype=float)
    weights = weights / weights.sum()
    out = np.zeros((len(predictions[0]), 3), dtype=float)
    for pred, weight in zip(predictions, weights):
        pred = np.asarray(pred, dtype=int).ravel()
        out[np.arange(len(pred)), pred] += float(weight)
    return np.argmax(out, axis=1).astype(int)


def scores_to_pred(scores: np.ndarray) -> np.ndarray:
    return np.argmax(np.asarray(scores, dtype=float), axis=1).astype(int)


def weighted_score_mean(scores: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    if len(scores) == 1:
        return np.asarray(scores[0], dtype=float)
    weights = np.asarray(weights, dtype=float)
    if weights.sum() <= 0:
        weights = np.ones(len(scores), dtype=float)
    weights = weights / weights.sum()
    return np.tensordot(weights, np.stack(scores, axis=0), axes=(0, 0))


def confidence_switch_by_scores(
    hard_pred: np.ndarray,
    soft_scores: np.ndarray,
    margin: float,
    allow_switch: np.ndarray | None = None,
    allowed_transition: tuple[int, int] | None = None,
) -> np.ndarray:
    hard_pred = np.asarray(hard_pred, dtype=int).ravel()
    soft_scores = np.asarray(soft_scores, dtype=float)
    soft_pred = scores_to_pred(soft_scores)
    sorted_scores = np.sort(soft_scores, axis=1)
    confidence_margin = sorted_scores[:, -1] - sorted_scores[:, -2]
    switch_mask = (soft_pred != hard_pred) & (confidence_margin >= margin)
    if allow_switch is not None:
        switch_mask = switch_mask & np.asarray(allow_switch, dtype=bool).ravel()
    if allowed_transition is not None:
        from_label, to_label = allowed_transition
        switch_mask = switch_mask & (hard_pred == int(from_label)) & (soft_pred == int(to_label))
    return np.where(switch_mask, soft_pred, hard_pred).astype(int)


def confidence_agreement_vote(
    primary: np.ndarray,
    secondary: np.ndarray,
    fallback: np.ndarray,
) -> np.ndarray:
    primary = np.asarray(primary, dtype=int).ravel()
    secondary = np.asarray(secondary, dtype=int).ravel()
    fallback = np.asarray(fallback, dtype=int).ravel()
    return np.where(primary == secondary, primary, fallback).astype(int)


def disagreement_pattern_stats(
    strategy_names: list[str],
    predictions: dict[str, np.ndarray],
    y_true: np.ndarray,
) -> dict[tuple[str, int, int], dict[str, int]]:
    if len(strategy_names) != 3:
        return {}
    pred_cols = [np.asarray(predictions[name], dtype=int).ravel() for name in strategy_names]
    y_true = np.asarray(y_true, dtype=int).ravel()
    stats: dict[tuple[str, int, int], dict[str, int]] = {}
    for row_idx, vals in enumerate(zip(*pred_cols)):
        labels = [int(value) for value in vals]
        counts = np.bincount(labels, minlength=3)
        if counts.max() != 2:
            continue
        majority_label = int(np.argmax(counts))
        odd_idx = next(idx for idx, value in enumerate(labels) if value != majority_label)
        odd_label = labels[odd_idx]
        key = (strategy_names[odd_idx], majority_label, odd_label)
        row = stats.setdefault(key, {"n": 0, "majority_correct": 0, "odd_correct": 0})
        row["n"] += 1
        row["majority_correct"] += int(majority_label == int(y_true[row_idx]))
        row["odd_correct"] += int(odd_label == int(y_true[row_idx]))
    return stats


def pattern_switch_vote(
    strategy_names: list[str],
    predictions: dict[str, np.ndarray],
    switch_keys: set[tuple[str, int, int]],
) -> np.ndarray:
    ordered_preds = [np.asarray(predictions[name], dtype=int).ravel() for name in strategy_names]
    out = hard_vote(ordered_preds)
    if len(strategy_names) != 3 or not switch_keys:
        return out
    for row_idx, vals in enumerate(zip(*ordered_preds)):
        labels = [int(value) for value in vals]
        counts = np.bincount(labels, minlength=3)
        if counts.max() != 2:
            continue
        majority_label = int(np.argmax(counts))
        odd_idx = next(idx for idx, value in enumerate(labels) if value != majority_label)
        odd_label = labels[odd_idx]
        key = (strategy_names[odd_idx], majority_label, odd_label)
        if key in switch_keys:
            out[row_idx] = odd_label
    return out.astype(int)


def add_pattern_switch_candidates(
    strategy_names: list[str],
    val_predictions: dict[str, np.ndarray],
    test_predictions: dict[str, np.ndarray],
    y_val: np.ndarray,
    out_val: dict[str, np.ndarray],
    out_test: dict[str, np.ndarray],
) -> None:
    stats = disagreement_pattern_stats(strategy_names, val_predictions, y_val)
    if not stats:
        return
    variants = {
        "fusion_pattern_switch_valfit_min2_margin1": (2, 1),
        "fusion_pattern_switch_valfit_min3_margin1": (3, 1),
        "fusion_pattern_switch_valfit_min4_margin1": (4, 1),
        "fusion_pattern_switch_valfit_min3_margin2": (3, 2),
    }
    for name, (min_support, min_margin) in variants.items():
        switch_keys = {
            key
            for key, row in stats.items()
            if row["n"] >= min_support
            and row["odd_correct"] - row["majority_correct"] >= min_margin
        }
        out_val[name] = pattern_switch_vote(strategy_names, val_predictions, switch_keys)
        out_test[name] = pattern_switch_vote(strategy_names, test_predictions, switch_keys)


def meta_feature_matrix(strategy_names: list[str], predictions: dict[str, np.ndarray]) -> np.ndarray:
    parts: list[np.ndarray] = []
    label_columns: list[np.ndarray] = []
    for name in strategy_names:
        pred = np.asarray(predictions[name], dtype=int).ravel()
        label_columns.append(pred)
        one_hot = np.zeros((len(pred), 3), dtype=float)
        one_hot[np.arange(len(pred)), pred] = 1.0
        parts.append(one_hot)
    labels = np.vstack(label_columns).T.astype(float)
    parts.append(labels / 2.0)
    parts.append(labels.mean(axis=1, keepdims=True) / 2.0)
    parts.append(labels.std(axis=1, keepdims=True) / 2.0)
    for left_idx in range(len(strategy_names)):
        for right_idx in range(left_idx + 1, len(strategy_names)):
            agree = (label_columns[left_idx] == label_columns[right_idx]).astype(float).reshape(-1, 1)
            parts.append(agree)
    return np.hstack(parts)


def add_meta_fusion_candidates(
    strategy_names: list[str],
    val_predictions: dict[str, np.ndarray],
    test_predictions: dict[str, np.ndarray],
    y_val: np.ndarray,
    out_val: dict[str, np.ndarray],
    out_test: dict[str, np.ndarray],
    seed: int,
) -> None:
    if len(strategy_names) < 2:
        return
    X_val_meta = meta_feature_matrix(strategy_names, val_predictions)
    X_test_meta = meta_feature_matrix(strategy_names, test_predictions)
    meta_models = {
        "fusion_meta_logreg_valfit": LogisticRegression(
            C=0.5,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        ),
        "fusion_meta_tree2_valfit": DecisionTreeClassifier(
            max_depth=2,
            min_samples_leaf=12,
            class_weight="balanced",
            random_state=seed,
        ),
        "fusion_meta_tree3_valfit": DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=seed + 1,
        ),
    }
    for name, model in meta_models.items():
        model.fit(X_val_meta, y_val)
        out_val[name] = np.asarray(model.predict(X_val_meta), dtype=int).ravel()
        out_test[name] = np.asarray(model.predict(X_test_meta), dtype=int).ravel()


def fit_strategy_prediction(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_idx: np.ndarray,
    target_idx: np.ndarray,
    y_train_cls: np.ndarray,
    y_train_reg: np.ndarray,
    strategy: Strategy,
    base_args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    X_train = df.iloc[train_idx][feature_cols]
    X_target = df.iloc[target_idx][feature_cols]
    strategy_args = strategy_namespace(strategy, base_args)
    X_train, X_target = maybe_add_regression_meta(
        X_train,
        y_train_reg,
        X_target,
        strategy_args,
        seed + 77000,
    )
    predictions: list[np.ndarray] = []
    specs = member_specs(strategy_args)
    for idx, spec in enumerate(specs):
        model = build_member(spec, X_train.shape[1], seed + idx)
        fitted = clone(model)
        fitted.fit(X_train, y_train_cls)
        predictions.append(np.asarray(fitted.predict(X_target), dtype=int).ravel())
    return hard_vote(predictions)


def fit_strategy_output(
    df: pd.DataFrame,
    feature_cols: list[str],
    train_idx: np.ndarray,
    target_idx: np.ndarray,
    y_train_cls: np.ndarray,
    y_train_reg: np.ndarray,
    strategy: Strategy,
    base_args: argparse.Namespace,
    seed: int,
    y_target_cls: np.ndarray | None = None,
    member_weights: np.ndarray | None = None,
) -> StrategyOutput:
    X_train = df.iloc[train_idx][feature_cols]
    X_target = df.iloc[target_idx][feature_cols]
    strategy_args = strategy_namespace(strategy, base_args)
    X_train, X_target = maybe_add_regression_meta(
        X_train,
        y_train_reg,
        X_target,
        strategy_args,
        seed + 77000,
    )
    predictions: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    learned_weights: list[float] = []
    specs = member_specs(strategy_args)
    for idx, spec in enumerate(specs):
        model = build_member(spec, X_train.shape[1], seed + idx)
        fitted = clone(model)
        fitted.fit(X_train, y_train_cls)
        pred = np.asarray(fitted.predict(X_target), dtype=int).ravel()
        predictions.append(pred)
        if y_target_cls is None:
            _, fit_scale = normalized_member_scores(fitted, X_train)
            score, _ = normalized_member_scores(fitted, X_target, fit_scale)
        else:
            score, _ = normalized_member_scores(fitted, X_target)
            learned_weights.append(max(0.0, metrics(y_target_cls, pred)[base_args.selection_metric] - 1.0 / 3.0))
        scores.append(score)
    weights = np.asarray(learned_weights if y_target_cls is not None else member_weights, dtype=float)
    if weights.size != len(scores):
        weights = np.ones(len(scores), dtype=float)
    return StrategyOutput(
        hard=hard_vote(predictions),
        soft_mean_scores=np.mean(np.stack(scores, axis=0), axis=0),
        soft_weighted_scores=weighted_score_mean(scores, weights),
        member_weights=weights,
    )


def candidate_fusions(
    strategy_names: list[str],
    predictions: dict[str, np.ndarray],
    weights: dict[str, float],
    soft_mean_scores: dict[str, np.ndarray] | None = None,
    soft_weighted_scores: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    ordered_preds = [predictions[name] for name in strategy_names]
    ordered_weights = np.asarray([weights[name] for name in strategy_names], dtype=float)
    out: dict[str, np.ndarray] = {
        "fusion_majority_all": hard_vote(ordered_preds),
        "fusion_weighted_all": weighted_label_vote(ordered_preds, ordered_weights),
    }
    for name in strategy_names:
        out[f"strategy_{name}"] = predictions[name]
    if {"cwide_hard", "kmid2_hard", "regmeta_small9_hard"}.issubset(predictions):
        out["fusion_cwide_kmid2_agree_else_regmeta"] = confidence_agreement_vote(
            predictions["cwide_hard"],
            predictions["kmid2_hard"],
            predictions["regmeta_small9_hard"],
        )
    if {"cwide_hard", "kmid2_hard", "mixed_xgb_lgb_hard"}.issubset(predictions):
        out["fusion_cwide_kmid2_agree_else_mixed"] = confidence_agreement_vote(
            predictions["cwide_hard"],
            predictions["kmid2_hard"],
            predictions["mixed_xgb_lgb_hard"],
        )
    if soft_mean_scores and soft_weighted_scores:
        ordered_mean_scores = [soft_mean_scores[name] for name in strategy_names]
        ordered_member_weighted_scores = [soft_weighted_scores[name] for name in strategy_names]
        mean_soft = np.mean(np.stack(ordered_mean_scores, axis=0), axis=0)
        member_weighted_soft = np.mean(np.stack(ordered_member_weighted_scores, axis=0), axis=0)
        strategy_weighted_soft = weighted_score_mean(ordered_mean_scores, ordered_weights)
        both_weighted_soft = weighted_score_mean(ordered_member_weighted_scores, ordered_weights)
        majority = out["fusion_majority_all"]
        out["fusion_soft_mean_all"] = scores_to_pred(mean_soft)
        out["fusion_soft_memberweighted_all"] = scores_to_pred(member_weighted_soft)
        out["fusion_soft_strategyweighted_all"] = scores_to_pred(strategy_weighted_soft)
        out["fusion_soft_bothweighted_all"] = scores_to_pred(both_weighted_soft)
        strategy_disagrees = np.vstack([np.asarray(pred, dtype=int).ravel() for pred in ordered_preds]).T
        disagreement_mask = np.apply_along_axis(lambda row: len(set(row.tolist())) > 1, 1, strategy_disagrees)
        for margin in [
            0.05,
            0.10,
            0.20,
            0.35,
            0.45,
            0.50,
            0.55,
            0.65,
            0.75,
            0.80,
            0.85,
            0.90,
            0.95,
            1.00,
            1.05,
            1.10,
            1.20,
            1.40,
        ]:
            label = str(margin).replace(".", "p")
            out[f"fusion_majority_else_soft_mean_m{label}"] = confidence_switch_by_scores(majority, mean_soft, margin)
            out[f"fusion_majority_else_soft_bothweighted_m{label}"] = confidence_switch_by_scores(
                majority,
                both_weighted_soft,
                margin,
            )
            out[f"fusion_disagree_else_soft_mean_m{label}"] = confidence_switch_by_scores(
                majority,
                mean_soft,
                margin,
                disagreement_mask,
            )
            out[f"fusion_disagree_else_soft_bothweighted_m{label}"] = confidence_switch_by_scores(
                majority,
                both_weighted_soft,
                margin,
                disagreement_mask,
            )
            out[f"fusion_low_to_medium_soft_mean_m{label}"] = confidence_switch_by_scores(
                majority,
                mean_soft,
                margin,
                allowed_transition=(0, 1),
            )
            out[f"fusion_low_to_medium_soft_bothweighted_m{label}"] = confidence_switch_by_scores(
                majority,
                both_weighted_soft,
                margin,
                allowed_transition=(0, 1),
            )
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    selected_strategies: list[Strategy],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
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

    val_predictions: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    val_soft_mean_scores: dict[str, np.ndarray] = {}
    test_soft_mean_scores: dict[str, np.ndarray] = {}
    val_soft_weighted_scores: dict[str, np.ndarray] = {}
    test_soft_weighted_scores: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}
    strategy_rows: list[dict[str, object]] = []
    for strategy_idx, strategy in enumerate(selected_strategies):
        print(f"  Fold {fold}: fitting {strategy.name} validation members ...", flush=True)
        val_output = fit_strategy_output(
            df,
            feature_cols,
            train_idx,
            val_idx,
            y_train,
            y_reg[train_idx],
            strategy,
            args,
            args.seed + fold * 10000 + strategy_idx * 1000,
            y_target_cls=y_val,
        )
        pred_val = val_output.hard
        val_predictions[strategy.name] = pred_val
        val_soft_mean_scores[strategy.name] = val_output.soft_mean_scores
        val_soft_weighted_scores[strategy.name] = val_output.soft_weighted_scores
        val_metric = metrics(y_val, pred_val)[args.selection_metric]
        weights[strategy.name] = max(0.0, val_metric - 1.0 / 3.0)

        print(f"  Fold {fold}: refitting {strategy.name} on train+val ...", flush=True)
        test_output = fit_strategy_output(
            df,
            feature_cols,
            fit_idx,
            test_idx,
            y_fit,
            y_reg[fit_idx],
            strategy,
            args,
            args.seed + 900000 + fold * 10000 + strategy_idx * 1000,
            member_weights=val_output.member_weights,
        )
        pred_test = test_output.hard
        test_predictions[strategy.name] = pred_test
        test_soft_mean_scores[strategy.name] = test_output.soft_mean_scores
        test_soft_weighted_scores[strategy.name] = test_output.soft_weighted_scores
        strategy_rows.append(
            {
                "fold": fold,
                "strategy": strategy.name,
                **{f"val_{key}": value for key, value in metrics(y_val, pred_val).items()},
                **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
                "member_count": len(member_specs(strategy_namespace(strategy, args))),
            }
        )

    strategy_names = [strategy.name for strategy in selected_strategies]
    val_candidates = candidate_fusions(
        strategy_names,
        val_predictions,
        weights,
        val_soft_mean_scores,
        val_soft_weighted_scores,
    )
    test_candidates = candidate_fusions(
        strategy_names,
        test_predictions,
        weights,
        test_soft_mean_scores,
        test_soft_weighted_scores,
    )
    add_pattern_switch_candidates(
        strategy_names,
        val_predictions,
        test_predictions,
        y_val,
        val_candidates,
        test_candidates,
    )
    add_meta_fusion_candidates(
        strategy_names,
        val_predictions,
        test_predictions,
        y_val,
        val_candidates,
        test_candidates,
        args.seed + fold * 123,
    )

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    test_groups = df.iloc[test_idx]["group_plot_rep_n"].tolist()
    y_reg_test = y_reg[test_idx]
    for model_name, pred_val in val_candidates.items():
        pred_test = test_candidates[model_name]
        row = {
            "fold": fold,
            "model": model_name,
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
    return fold_rows, confusion_rows, prediction_rows + strategy_rows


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


def candidate_kind(model_name: str) -> str:
    if model_name.startswith("fusion_meta_") or "pattern_switch_valfit" in model_name:
        return "validation_fit"
    if model_name.startswith("strategy_"):
        return "single_strategy"
    if model_name.startswith("fusion_"):
        return "fixed_fusion"
    return "other"


def filter_reportable_summary(summary: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "all":
        return summary
    kinds = summary["model"].map(candidate_kind)
    if scope == "fixed_fusions":
        return summary[kinds.eq("fixed_fusion")]
    if scope == "low_to_medium_fixed_fusions":
        return summary[kinds.eq("fixed_fusion") & summary["model"].str.startswith("fusion_low_to_medium_")]
    if scope == "fixed_fusions_and_strategies":
        return summary[kinds.isin(["fixed_fusion", "single_strategy"])]
    raise ValueError(f"Unknown report selection scope: {scope}")


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    strategy_lookup = available_strategies()
    requested = [item.strip() for item in str(args.strategies).split(",") if item.strip()]
    unknown = sorted(set(requested).difference(strategy_lookup))
    if unknown:
        raise ValueError(f"Unknown strategies: {unknown}")
    selected_strategies = [strategy_lookup[name] for name in requested]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in range(1, int(args.n_folds) + 1):
        print(f"Evaluating fusion fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows, pred_rows = evaluate_fold(df, feature_cols, selected_strategies, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)
        prediction_rows.extend(pred_rows)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows, args.selection_metric).reset_index(drop=True)
    summary.insert(1, "candidate_kind", summary["model"].map(candidate_kind))
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "predictions_and_strategy_rows.csv", index=False, encoding="utf-8-sig")

    reportable_summary = filter_reportable_summary(summary, args.report_selection_scope)
    if reportable_summary.empty:
        raise ValueError(f"No reportable rows for selection scope: {args.report_selection_scope}")

    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "strategies": [strategy.name for strategy in selected_strategies],
        "selection_metric": args.selection_metric,
        "report_selection_scope": args.report_selection_scope,
        "best_by_validation": reportable_summary.iloc[0].to_dict(),
        "best_observed_test": reportable_summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict(),
        "best_by_validation_all_rows": summary.iloc[0].to_dict(),
        "best_observed_test_all_rows": summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict(),
        "strict_selection_note": (
            "Use best_by_validation for the selected report scope. "
            "fixed_fusions contains only predefined fusion rules; all includes validation-fit meta learners."
        ),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "predictions_csv": str(output_dir / "predictions_and_strategy_rows.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nStrategy fusion summary:")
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
