"""Nested train-only selection for group-level nitrogen classification.

This variant selects only label-independent ensemble rules (hard_all/soft_all)
using inner cross-validation on the outer training split. The outer validation
split is then used only as extra fitting data before predicting the held-out
test split.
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
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import concentration_to_level, thresholds_from_train
from optimize_group_ensemble_nitrogen_levels import (
    LEVEL_NAMES,
    build_enriched_group_features,
    build_member,
    hard_vote,
    member_specs,
    metrics,
    normalized_member_scores,
    soft_decision_vote,
)
from optimize_group_ensemble_refit_nitrogen_levels import build_parser as build_refit_parser


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_ensemble_nested_select"


def build_parser() -> argparse.ArgumentParser:
    parser = build_refit_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument(
        "--nested-candidates",
        default="hard_all,soft_all",
        help="Comma-separated label-independent ensemble rules to select by inner CV.",
    )
    return parser


def parse_candidates(value: str) -> list[str]:
    candidates = [item.strip() for item in value.split(",") if item.strip()]
    allowed = {"hard_all", "soft_all"}
    unknown = sorted(set(candidates).difference(allowed))
    if unknown:
        raise ValueError(f"Unknown nested candidate(s): {unknown}")
    if not candidates:
        raise ValueError("--nested-candidates must contain at least one rule.")
    return candidates


def predict_rule(rule: str, predictions: list[np.ndarray], scores: list[np.ndarray]) -> np.ndarray:
    if rule == "hard_all":
        return hard_vote(predictions)
    if rule == "soft_all":
        return soft_decision_vote(scores)
    raise ValueError(f"Unknown rule: {rule}")


def select_rule_by_inner_cv(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
    candidates: list[str],
) -> tuple[str, dict[str, dict[str, float]]]:
    specs = member_specs(args)
    splitter = StratifiedKFold(
        n_splits=int(args.inner_folds),
        shuffle=True,
        random_state=int(args.seed) + fold * 101,
    )
    y_true_parts: list[np.ndarray] = []
    pred_parts: dict[str, list[np.ndarray]] = {rule: [] for rule in candidates}

    for inner_id, (inner_fit_pos, inner_hold_pos) in enumerate(splitter.split(X_train, y_train), start=1):
        X_inner_fit = X_train.iloc[inner_fit_pos]
        y_inner_fit = y_train[inner_fit_pos]
        X_inner_hold = X_train.iloc[inner_hold_pos]
        y_inner_hold = y_train[inner_hold_pos]

        member_predictions: list[np.ndarray] = []
        member_scores: list[np.ndarray] = []
        for idx, spec in enumerate(specs):
            model = build_member(spec, len(feature_cols), args.seed + fold * 10000 + inner_id * 100 + idx)
            fitted = clone(model)
            fitted.fit(X_inner_fit, y_inner_fit)
            member_predictions.append(fitted.predict(X_inner_hold))
            score, _ = normalized_member_scores(fitted, X_inner_hold)
            member_scores.append(score)

        y_true_parts.append(y_inner_hold)
        for rule in candidates:
            pred_parts[rule].append(predict_rule(rule, member_predictions, member_scores))

    y_true = np.concatenate(y_true_parts)
    summary: dict[str, dict[str, float]] = {}
    for rule in candidates:
        pred = np.concatenate(pred_parts[rule])
        summary[rule] = metrics(y_true, pred)

    selected = sorted(
        candidates,
        key=lambda rule: (
            summary[rule][args.selection_metric],
            summary[rule]["macro_f1"],
            summary[rule]["accuracy"],
        ),
        reverse=True,
    )[0]
    return selected, summary


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
    candidates: list[str],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)

    y_train = concentration_to_level(y_reg[train_idx], *thresholds)
    y_fit = concentration_to_level(y_reg[fit_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)
    X_train = df.iloc[train_idx][feature_cols]
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    selected_rule, inner_summary = select_rule_by_inner_cv(
        X_train,
        y_train,
        feature_cols,
        fold,
        args,
        candidates,
    )

    specs = member_specs(args)
    refit_predictions: list[np.ndarray] = []
    refit_scores: list[np.ndarray] = []
    for idx, spec in enumerate(specs):
        model = build_member(spec, len(feature_cols), args.seed + 9000 + fold * 100 + idx)
        fitted = clone(model)
        fitted.fit(X_fit, y_fit)
        refit_predictions.append(fitted.predict(X_test))
        fit_score, fit_scale = normalized_member_scores(fitted, X_fit)
        del fit_score
        test_score, _ = normalized_member_scores(fitted, X_test, fit_scale)
        refit_scores.append(test_score)

    pred_test = predict_rule(selected_rule, refit_predictions, refit_scores)
    row = {
        "fold": fold,
        "model": selected_rule,
        "inner_selection_metric": args.selection_metric,
        "low_threshold": float(thresholds[0]),
        "high_threshold": float(thresholds[1]),
        **{f"inner_{key}": value for key, value in inner_summary[selected_rule].items()},
        **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
    }
    for rule, rule_metrics in inner_summary.items():
        for key, value in rule_metrics.items():
            row[f"candidate_{rule}_inner_{key}"] = value

    confusion_rows: list[dict[str, object]] = []
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
    for true_idx in range(3):
        for pred_idx in range(3):
            confusion_rows.append(
                {
                    "fold": fold,
                    "model": selected_rule,
                    "true_level": LEVEL_NAMES[true_idx],
                    "pred_level": LEVEL_NAMES[pred_idx],
                    "count": int(cm[true_idx, pred_idx]),
                }
            )
    return row, confusion_rows


def summarize(fold_rows: list[dict[str, object]]) -> dict[str, object]:
    df = pd.DataFrame(fold_rows)
    return {
        "model": "nested_inner_cv_selected",
        "selected_models_by_fold": df["model"].astype(str).tolist(),
        "inner_accuracy": float(df["inner_accuracy"].mean()),
        "inner_balanced_accuracy": float(df["inner_balanced_accuracy"].mean()),
        "inner_macro_f1": float(df["inner_macro_f1"].mean()),
        "test_accuracy": float(df["test_accuracy"].mean()),
        "test_balanced_accuracy": float(df["test_balanced_accuracy"].mean()),
        "test_macro_f1": float(df["test_macro_f1"].mean()),
        "test_accuracy_std": float(df["test_accuracy"].std()),
        "test_balanced_accuracy_std": float(df["test_balanced_accuracy"].std()),
        "test_macro_f1_std": float(df["test_macro_f1"].std()),
    }


def fit_final_bundle(df: pd.DataFrame, feature_cols: list[str], args: argparse.Namespace) -> dict[str, object]:
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg, threshold_args)
    y = concentration_to_level(y_reg, *thresholds)
    X = df[feature_cols]
    entries = []
    for idx, spec in enumerate(member_specs(args)):
        model = build_member(spec, len(feature_cols), args.seed + 12000 + idx)
        fitted = clone(model)
        fitted.fit(X, y)
        entries.append({"spec": spec, "model": fitted})
    return {
        "feature_cols": feature_cols,
        "thresholds": thresholds,
        "members": entries,
        "prediction_rule": "Nested inner-CV selects hard_all or soft_all per deployment fold; final bundle stores all members.",
    }


def main() -> None:
    args = build_parser().parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = parse_candidates(args.nested_candidates)
    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False)

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for fold in range(1, args.n_folds + 1):
        print(f"Evaluating nested-select fold {fold}/{args.n_folds} ...", flush=True)
        row, cm_rows = evaluate_fold(df, feature_cols, fold, args, candidates)
        fold_rows.append(row)
        confusion_rows.extend(cm_rows)

    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False)
    pd.DataFrame(confusion_rows).to_csv(output_dir / "confusion_matrices.csv", index=False)
    summary = summarize(fold_rows)
    pd.DataFrame([summary]).to_csv(output_dir / "ensemble_summary.csv", index=False)
    bundle = fit_final_bundle(df, feature_cols, args)
    joblib.dump(bundle, output_dir / "final_group_nested_select_bundle.joblib")
    run_summary = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "member_count": int(len(member_specs(args))),
        "selection_metric": args.selection_metric,
        "inner_folds": int(args.inner_folds),
        "nested_candidates": candidates,
        "best_by_nested_train_cv": summary,
        "note": (
            "The ensemble rule is selected by inner CV on the outer training split only; "
            "outer validation is used only for final refit before held-out test prediction."
        ),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "feature_csv": str(output_dir / "enriched_group_features.csv"),
        "model_bundle": str(output_dir / "final_group_nested_select_bundle.joblib"),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nNested-select summary:")
    print(pd.DataFrame([summary]).to_string(index=False))
    print(json.dumps(run_summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
