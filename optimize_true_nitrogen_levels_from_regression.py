"""Optimize true nitrogen level classification through regression scores.

The target is still the measured `Leaf nitrogen concentration`. This script
trains regressors on continuous leaf nitrogen concentration, then converts the
predicted score into low/medium/high classes.

Three conversion modes are evaluated:

1. true_thresholds: bin regression predictions by the training-set true tertiles.
2. linear_calibrated: fit y = a * pred + b on validation, then bin by true tertiles.
3. val_score_cutoffs: choose score cutoffs on validation to maximize macro-F1.

The third mode uses only validation labels for cutoff selection and evaluates on
the fixed test set afterward.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from corn_nitrogen_ai.train_ml import _indices_from_split_file, select_feature_columns
from nitrogen_level_classifier import (
    CLASS_NAMES,
    DEFAULT_FEATURES,
    DEFAULT_SPLITS,
    concentration_to_level,
    load_dataset,
    thresholds_from_train,
)


DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/true_level_regression_cutoffs"


@dataclass(frozen=True)
class RegressionSpec:
    """One feature/model/selector setting."""

    feature_set: str
    model_name: str


class ScoreCutoffClassifier:
    """Wrap a regressor and convert its score into 0/1/2 level labels."""

    def __init__(self, regressor: object, score_cutoffs: tuple[float, float]) -> None:
        self.regressor = regressor
        self.score_cutoffs = (float(score_cutoffs[0]), float(score_cutoffs[1]))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        scores = np.asarray(self.regressor.predict(X), dtype=float).ravel()
        labels = np.ones(len(scores), dtype=int)
        labels[scores < self.score_cutoffs[0]] = 0
        labels[scores >= self.score_cutoffs[1]] = 2
        return labels

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.regressor.predict(X), dtype=float).ravel()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--features-csv", default=DEFAULT_FEATURES)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--view", default="R3")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["color", "color_texture", "color_vegetation_texture", "all"],
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "ridge",
            "select40_bayesian",
            "select60_bayesian",
            "select80_bayesian",
            "extra_trees",
            "random_forest",
            "gradient_boosting",
            "tree_vote",
            "svr_rbf",
        ],
    )
    parser.add_argument("--force-features", action="store_true")
    return parser


def selection_k(name: str, n_features: int) -> int:
    """Parse selectK model names."""
    if name == "select40_bayesian":
        return min(40, n_features)
    if name == "select60_bayesian":
        return min(60, n_features)
    if name == "select80_bayesian":
        return min(80, n_features)
    raise ValueError(f"Not a selectK model: {name}")


def build_regressor(model_name: str, n_features: int, seed: int) -> object:
    """Create one continuous-concentration regressor."""
    tree_count = 220
    if model_name == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=seed)),
            ]
        )
    if model_name in {"select40_bayesian", "select60_bayesian", "select80_bayesian"}:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("selector", SelectKBest(score_func=f_regression, k=selection_k(model_name, n_features))),
                ("model", BayesianRidge()),
            ]
        )
    if model_name == "extra_trees":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesRegressor(
                        n_estimators=tree_count,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=tree_count,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        random_state=seed,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_name == "gradient_boosting":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=220,
                        learning_rate=0.03,
                        max_depth=2,
                        min_samples_leaf=4,
                        subsample=0.85,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_name == "tree_vote":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    VotingRegressor(
                        estimators=[
                            (
                                "rf",
                                RandomForestRegressor(
                                    n_estimators=180,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                    random_state=seed,
                                    n_jobs=-1,
                                ),
                            ),
                            (
                                "et",
                                ExtraTreesRegressor(
                                    n_estimators=180,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                    random_state=seed,
                                    n_jobs=-1,
                                ),
                            ),
                            (
                                "gb",
                                GradientBoostingRegressor(
                                    n_estimators=180,
                                    learning_rate=0.03,
                                    max_depth=2,
                                    min_samples_leaf=4,
                                    subsample=0.85,
                                    random_state=seed,
                                ),
                            ),
                        ],
                    ),
                ),
            ]
        )
    if model_name == "svr_rbf":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("selector", SelectKBest(score_func=f_regression, k=min(80, n_features))),
                ("model", SVR(C=10.0, epsilon=0.04, gamma="scale")),
            ]
        )
    raise ValueError(f"Unknown regressor: {model_name}")


def make_specs(feature_sets: list[str], models: list[str]) -> list[RegressionSpec]:
    return [RegressionSpec(feature_set, model_name) for feature_set in feature_sets for model_name in models]


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def labels_from_score(scores: np.ndarray, cutoffs: tuple[float, float]) -> np.ndarray:
    """Convert model scores into 0/1/2 labels."""
    labels = np.ones(len(scores), dtype=int)
    labels[scores < cutoffs[0]] = 0
    labels[scores >= cutoffs[1]] = 2
    return labels


def fit_linear_calibration(pred_val: np.ndarray, y_val: np.ndarray) -> tuple[float, float]:
    """Fit y = slope * pred + intercept on validation predictions."""
    if len(pred_val) < 8 or float(np.std(pred_val)) < 1e-8:
        return 1.0, 0.0
    slope, intercept = np.polyfit(pred_val.astype(float), y_val.astype(float), deg=1)
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return 1.0, 0.0
    return float(np.clip(slope, 0.2, 3.0)), float(intercept)


def search_score_cutoffs(scores: np.ndarray, y_labels: np.ndarray) -> tuple[float, float, float]:
    """Find score cutoffs that maximize validation macro-F1."""
    unique = np.unique(np.asarray(scores, dtype=float))
    if len(unique) < 4:
        q1, q2 = np.quantile(scores, [1 / 3, 2 / 3])
        pred = labels_from_score(scores, (float(q1), float(q2)))
        return float(q1), float(q2), float(f1_score(y_labels, pred, average="macro"))
    candidates = np.quantile(unique, np.linspace(0.12, 0.88, 25))
    best_low = float(candidates[0])
    best_high = float(candidates[-1])
    best_score = -np.inf
    for low in candidates:
        for high in candidates:
            if high <= low:
                continue
            pred = labels_from_score(scores, (float(low), float(high)))
            score = float(f1_score(y_labels, pred, average="macro"))
            if score > best_score:
                best_score = score
                best_low = float(low)
                best_high = float(high)
    return best_low, best_high, best_score


def add_result_row(
    rows: list[dict[str, object]],
    spec: RegressionSpec,
    fold: int,
    mode: str,
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    score_cutoffs: tuple[float, float],
    true_thresholds: tuple[float, float],
) -> None:
    rows.append(
        {
            "feature_set": spec.feature_set,
            "model": spec.model_name,
            "fold": fold,
            "mode": mode,
            "score_low_cutoff": score_cutoffs[0],
            "score_high_cutoff": score_cutoffs[1],
            "true_low_threshold": true_thresholds[0],
            "true_high_threshold": true_thresholds[1],
            **{f"val_{key}": value for key, value in val_metrics.items()},
            **{f"test_{key}": value for key, value in test_metrics.items()},
        }
    )


def summarize(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    grouped = df.groupby(["feature_set", "model", "mode"], as_index=False)
    mean = grouped[
        [
            "val_accuracy",
            "val_balanced_accuracy",
            "val_macro_f1",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_macro_f1",
        ]
    ].mean()
    std = grouped[["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]].std().rename(
        columns={
            "test_accuracy": "test_accuracy_std",
            "test_balanced_accuracy": "test_balanced_accuracy_std",
            "test_macro_f1": "test_macro_f1_std",
        }
    )
    summary = mean.merge(std, on=["feature_set", "model", "mode"], how="left")
    return summary.sort_values(["val_macro_f1", "test_macro_f1"], ascending=False).reset_index(drop=True)


def run_search(args: argparse.Namespace) -> dict[str, object]:
    """Run regression-score level classification search."""
    args.label_mode = "quantile"
    args.feature_set = "all"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, _, target_col = load_dataset(args)
    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    y_reg = df["target"].astype(float).to_numpy()

    specs = make_specs(args.feature_sets, args.models)
    rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    for spec_idx, spec in enumerate(specs, start=1):
        feature_cols = select_feature_columns(all_feature_cols, spec.feature_set)
        X = df[feature_cols]
        print(
            f"[{spec_idx}/{len(specs)}] feature_set={spec.feature_set}, "
            f"model={spec.model_name}, features={len(feature_cols)}"
        )
        for fold in range(1, args.n_folds + 1):
            train_idx, val_idx, test_idx = _indices_from_split_file(
                df,
                Path(args.splits_dir) / f"fold_{fold}.csv",
                f"fold_{fold}",
            )
            true_thresholds = thresholds_from_train(y_reg[train_idx], args)
            y_val = concentration_to_level(y_reg[val_idx], *true_thresholds)
            y_test = concentration_to_level(y_reg[test_idx], *true_thresholds)

            regressor = build_regressor(
                spec.model_name,
                len(feature_cols),
                args.seed + fold * 100 + spec_idx,
            )
            fitted = clone(regressor)
            fitted.fit(X.iloc[train_idx], y_reg[train_idx])
            score_val = np.asarray(fitted.predict(X.iloc[val_idx]), dtype=float).ravel()
            score_test = np.asarray(fitted.predict(X.iloc[test_idx]), dtype=float).ravel()

            conversions: list[tuple[str, tuple[float, float], np.ndarray, np.ndarray]] = []
            conversions.append(
                (
                    "true_thresholds",
                    true_thresholds,
                    concentration_to_level(score_val, *true_thresholds),
                    concentration_to_level(score_test, *true_thresholds),
                )
            )

            slope, intercept = fit_linear_calibration(score_val, y_reg[val_idx])
            calibrated_val = slope * score_val + intercept
            calibrated_test = slope * score_test + intercept
            conversions.append(
                (
                    "linear_calibrated",
                    true_thresholds,
                    concentration_to_level(calibrated_val, *true_thresholds),
                    concentration_to_level(calibrated_test, *true_thresholds),
                )
            )

            score_low, score_high, _ = search_score_cutoffs(score_val, y_val)
            conversions.append(
                (
                    "val_score_cutoffs",
                    (score_low, score_high),
                    labels_from_score(score_val, (score_low, score_high)),
                    labels_from_score(score_test, (score_low, score_high)),
                )
            )

            for mode, score_cutoffs, pred_val, pred_test in conversions:
                val_metrics = evaluate_labels(y_val, pred_val)
                test_metrics = evaluate_labels(y_test, pred_test)
                add_result_row(
                    rows,
                    spec,
                    fold,
                    mode,
                    val_metrics,
                    test_metrics,
                    score_cutoffs,
                    true_thresholds,
                )
                cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
                for true_idx in range(3):
                    for pred_idx in range(3):
                        confusion_rows.append(
                            {
                                "feature_set": spec.feature_set,
                                "model": spec.model_name,
                                "mode": mode,
                                "fold": fold,
                                "true_level": CLASS_NAMES[true_idx],
                                "pred_level": CLASS_NAMES[pred_idx],
                                "count": int(cm[true_idx, pred_idx]),
                            }
                        )

    fold_results = pd.DataFrame(rows)
    summary = summarize(rows)
    confusion = pd.DataFrame(confusion_rows)
    fold_results.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    best = summary.iloc[0].to_dict()
    best_feature_cols = select_feature_columns(all_feature_cols, str(best["feature_set"]))
    final_regressor = build_regressor(str(best["model"]), len(best_feature_cols), args.seed)
    final_regressor.fit(df[best_feature_cols], y_reg)
    final_true_thresholds = thresholds_from_train(y_reg, args)
    final_labels = concentration_to_level(y_reg, *final_true_thresholds)
    final_scores = np.asarray(final_regressor.predict(df[best_feature_cols]), dtype=float).ravel()
    if best["mode"] == "true_thresholds":
        final_score_cutoffs = final_true_thresholds
    else:
        final_score_cutoffs = search_score_cutoffs(final_scores, final_labels)[:2]
    final_model = ScoreCutoffClassifier(final_regressor, final_score_cutoffs)

    bundle = {
        "model": final_model,
        "feature_cols": best_feature_cols,
        "target_column": str(target_col),
        "label_mode": "quantile",
        "class_names": CLASS_NAMES,
        "thresholds": final_true_thresholds,
        "score_cutoffs": final_score_cutoffs,
        "best_model": f"regression_{best['model']}__{best['mode']}__{best['feature_set']}",
        "feature_set": str(best["feature_set"]),
        "selection_note": "regressor and score conversion selected by mean validation macro-F1; final score_cutoffs fitted on all rows for demo use",
    }
    joblib.dump(bundle, output_dir / "final_model_bundle.joblib")

    run_summary = {
        "target_column": str(target_col),
        "label_mode": "quantile",
        "view": args.view,
        "plant": args.plant,
        "rows": int(len(df)),
        "searched_candidates": int(len(specs)),
        "best_by_validation": best,
        "final_thresholds": [float(final_true_thresholds[0]), float(final_true_thresholds[1])],
        "final_score_cutoffs": [float(final_score_cutoffs[0]), float(final_score_cutoffs[1])],
        "candidate_summary_csv": str(output_dir / "candidate_summary.csv"),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "model_bundle": str(output_dir / "final_model_bundle.joblib"),
        "selection_note": "Official candidate is selected by validation, not by test.",
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nTop candidates by validation macro-F1:")
    print(
        summary.head(15)[
            [
                "feature_set",
                "model",
                "mode",
                "val_macro_f1",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
            ]
        ].to_string(index=False)
    )
    print("\nSaved:")
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    return run_summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run_search(args)


if __name__ == "__main__":
    main()
