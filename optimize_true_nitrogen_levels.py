"""Search better models for true leaf nitrogen low/medium/high classification.

This script is intentionally separate from the existing regression demo and from
`nitrogen_level_classifier.py`. It only optimizes the biologically meaningful
classification task: low/medium/high levels derived from measured
`Leaf nitrogen concentration`.

The fixed test set is evaluated for reporting, while the recommended candidate
is selected by mean validation macro-F1.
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from corn_nitrogen_ai.train_ml import _indices_from_split_file, select_feature_columns
from nitrogen_level_classifier import (
    CLASS_NAMES,
    DEFAULT_FEATURES,
    DEFAULT_SPLITS,
    concentration_to_level,
    load_dataset,
    thresholds_from_train,
)


DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/true_level_optimization"


@dataclass(frozen=True)
class CandidateSpec:
    """One feature/model/selector setting to evaluate."""

    feature_set: str
    selector: str
    model_name: str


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
            "svc_rbf_c05",
            "logistic_c03",
            "logistic_c1",
            "svc_rbf_c1",
            "svc_rbf_c2",
            "svc_rbf_c3",
            "svc_rbf_c5",
            "lda_shrinkage",
            "extra_trees_leaf2",
            "random_forest_leaf2",
            "gb_depth1",
            "gb_depth2",
        ],
    )
    parser.add_argument("--force-features", action="store_true")
    return parser


def selector_size(selector: str, n_features: int) -> int | None:
    """Return requested SelectKBest size, or None for no selector."""
    if selector == "none":
        return None
    if not selector.startswith("f"):
        raise ValueError(f"Unknown selector: {selector}")
    requested = int(selector[1:])
    return max(1, min(requested, n_features))


def build_model(model_name: str, seed: int) -> object:
    """Create one classifier model."""
    if model_name == "logistic_c03":
        return LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=seed)
    if model_name == "logistic_c1":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    if model_name == "svc_rbf_c05":
        return SVC(C=0.5, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_rbf_c1":
        return SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_rbf_c2":
        return SVC(C=2.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_rbf_c3":
        return SVC(C=3.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_rbf_c5":
        return SVC(C=5.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_rbf_c10":
        return SVC(C=10.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "lda_shrinkage":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if model_name == "extra_trees_leaf2":
        return ExtraTreesClassifier(
            n_estimators=260,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "random_forest_leaf2":
        return RandomForestClassifier(
            n_estimators=260,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
    if model_name == "gb_depth1":
        return GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.04,
            max_depth=1,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=seed,
        )
    if model_name == "gb_depth2":
        return GradientBoostingClassifier(
            n_estimators=160,
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")


def needs_scaling(model_name: str) -> bool:
    """Whether the model benefits from standardized features."""
    return model_name.startswith(("logistic", "svc", "lda"))


def make_pipeline(model_name: str, selector: str, n_features: int, seed: int) -> Pipeline:
    """Build a leakage-safe pipeline. Selector is fitted inside each fold."""
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    k = selector_size(selector, n_features)
    if k is not None:
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
    if needs_scaling(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", build_model(model_name, seed)))
    return Pipeline(steps)


def make_candidate_specs(feature_sets: list[str], models: list[str]) -> list[CandidateSpec]:
    """Create a compact but diverse search grid."""
    specs: list[CandidateSpec] = []
    for feature_set in feature_sets:
        for model_name in models:
            if model_name in {"extra_trees_leaf2", "random_forest_leaf2"}:
                selectors = ["none", "f80", "f160"]
            elif model_name.startswith("gb"):
                selectors = ["none", "f80"]
            elif model_name.startswith("svc"):
                selectors = ["f20", "f40", "f60", "f80", "f120", "f160", "f240"]
            else:
                selectors = ["none", "f40", "f80", "f160"]
            specs.extend(CandidateSpec(feature_set, selector, model_name) for selector in selectors)
    return specs


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def summarize_fold_rows(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Aggregate fold-level rows into candidate-level means and standard deviations."""
    df = pd.DataFrame(rows)
    grouped = df.groupby(["feature_set", "selector", "model"], as_index=False)
    mean = grouped[["val_accuracy", "val_balanced_accuracy", "val_macro_f1", "test_accuracy", "test_balanced_accuracy", "test_macro_f1"]].mean()
    std = grouped[["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]].std().rename(
        columns={
            "test_accuracy": "test_accuracy_std",
            "test_balanced_accuracy": "test_balanced_accuracy_std",
            "test_macro_f1": "test_macro_f1_std",
        }
    )
    summary = mean.merge(std, on=["feature_set", "selector", "model"], how="left")
    return summary.sort_values(["val_macro_f1", "test_macro_f1"], ascending=False).reset_index(drop=True)


def run_search(args: argparse.Namespace) -> dict[str, object]:
    """Run validation-selected model search and package the best candidate."""
    args.label_mode = "quantile"
    args.feature_set = "all"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, _, target_col = load_dataset(args)
    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    y_reg = df["target"].astype(float).to_numpy()

    specs = make_candidate_specs(args.feature_sets, args.models)
    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    for spec_idx, spec in enumerate(specs, start=1):
        feature_cols = select_feature_columns(all_feature_cols, spec.feature_set)
        X = df[feature_cols]
        print(
            f"[{spec_idx}/{len(specs)}] feature_set={spec.feature_set}, "
            f"selector={spec.selector}, model={spec.model_name}, features={len(feature_cols)}"
        )
        for fold in range(1, args.n_folds + 1):
            split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
            train_idx, val_idx, test_idx = _indices_from_split_file(df, split_csv, f"fold_{fold}")
            thresholds = thresholds_from_train(y_reg[train_idx], args)
            y_train = concentration_to_level(y_reg[train_idx], *thresholds)
            y_val = concentration_to_level(y_reg[val_idx], *thresholds)
            y_test = concentration_to_level(y_reg[test_idx], *thresholds)

            model = make_pipeline(
                spec.model_name,
                spec.selector,
                len(feature_cols),
                args.seed + fold * 100 + spec_idx,
            )
            fitted = clone(model)
            fitted.fit(X.iloc[train_idx], y_train)
            pred_val = fitted.predict(X.iloc[val_idx])
            pred_test = fitted.predict(X.iloc[test_idx])
            val_metrics = evaluate_labels(y_val, pred_val)
            test_metrics = evaluate_labels(y_test, pred_test)
            fold_rows.append(
                {
                    "feature_set": spec.feature_set,
                    "selector": spec.selector,
                    "model": spec.model_name,
                    "fold": fold,
                    "features": len(feature_cols),
                    "low_threshold": thresholds[0],
                    "high_threshold": thresholds[1],
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                    **{f"test_{key}": value for key, value in test_metrics.items()},
                }
            )
            cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
            for true_idx in range(3):
                for pred_idx in range(3):
                    confusion_rows.append(
                        {
                            "feature_set": spec.feature_set,
                            "selector": spec.selector,
                            "model": spec.model_name,
                            "fold": fold,
                            "true_level": CLASS_NAMES[true_idx],
                            "pred_level": CLASS_NAMES[pred_idx],
                            "count": int(cm[true_idx, pred_idx]),
                        }
                    )

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize_fold_rows(fold_rows)
    confusion = pd.DataFrame(confusion_rows)

    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    best = summary.iloc[0].to_dict()
    best_feature_cols = select_feature_columns(all_feature_cols, str(best["feature_set"]))
    final_thresholds = thresholds_from_train(y_reg, args)
    y_final = concentration_to_level(y_reg, *final_thresholds)
    final_model = make_pipeline(
        str(best["model"]),
        str(best["selector"]),
        len(best_feature_cols),
        args.seed,
    )
    final_model.fit(df[best_feature_cols], y_final)

    bundle = {
        "model": final_model,
        "feature_cols": best_feature_cols,
        "target_column": str(target_col),
        "label_mode": "quantile",
        "class_names": CLASS_NAMES,
        "thresholds": final_thresholds,
        "best_model": f"{best['model']}__{best['selector']}__{best['feature_set']}",
        "feature_set": str(best["feature_set"]),
        "selection_note": "candidate selected by mean validation macro-F1; final_thresholds fitted on all available rows for demo use",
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
        "final_thresholds": [float(final_thresholds[0]), float(final_thresholds[1])],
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
        summary.head(12)[
            [
                "feature_set",
                "selector",
                "model",
                "val_macro_f1",
                "test_accuracy",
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
