"""PLS-DA style latent-feature classifiers for nitrogen level classification."""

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
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_plsda_optimization"


class PLSDATransformer(BaseEstimator, TransformerMixin):
    def __init__(self, n_components: int = 8) -> None:
        self.n_components = n_components

    def fit(self, X, y):
        y = np.asarray(y, dtype=int).ravel()
        y_onehot = np.zeros((len(y), 3), dtype=float)
        y_onehot[np.arange(len(y)), y] = 1.0
        n_components = max(1, min(int(self.n_components), int(X.shape[1]), int(X.shape[0]) - 1))
        self.model_ = PLSRegression(n_components=n_components, scale=False)
        self.model_.fit(X, y_onehot)
        return self

    def transform(self, X):
        return self.model_.transform(X)


@dataclass(frozen=True)
class PLSDASpec:
    name: str
    n_components: int
    classifier: str
    c_value: float | None = None
    n_neighbors: int | None = None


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
    parser.add_argument("--components", default="2,4,6,8,12,16,24,32,48")
    parser.add_argument("--classifiers", default="logreg,rbf_svc,lda,gnb,knn")
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="accuracy",
    )
    return parser


def parse_int_list(values: str) -> list[int]:
    return [int(item.strip()) for item in values.split(",") if item.strip()]


def specs_from_args(args: argparse.Namespace) -> list[PLSDASpec]:
    components = parse_int_list(args.components)
    classifiers = {item.strip() for item in str(args.classifiers).split(",") if item.strip()}
    specs: list[PLSDASpec] = []
    for n_components in components:
        if "logreg" in classifiers:
            for c_value in [0.1, 0.3, 1.0, 3.0]:
                specs.append(
                    PLSDASpec(
                        name=f"pls{n_components}_logreg_c{str(c_value).replace('.', 'p')}",
                        n_components=n_components,
                        classifier="logreg",
                        c_value=c_value,
                    )
                )
        if "rbf_svc" in classifiers:
            for c_value in [0.5, 1.0, 2.0]:
                specs.append(
                    PLSDASpec(
                        name=f"pls{n_components}_rbfsvc_c{str(c_value).replace('.', 'p')}",
                        n_components=n_components,
                        classifier="rbf_svc",
                        c_value=c_value,
                    )
                )
        if "lda" in classifiers:
            specs.append(PLSDASpec(name=f"pls{n_components}_lda", n_components=n_components, classifier="lda"))
        if "gnb" in classifiers:
            specs.append(PLSDASpec(name=f"pls{n_components}_gnb", n_components=n_components, classifier="gnb"))
        if "knn" in classifiers:
            for n_neighbors in [5, 9, 15]:
                specs.append(
                    PLSDASpec(
                        name=f"pls{n_components}_knn{n_neighbors}",
                        n_components=n_components,
                        classifier="knn",
                        n_neighbors=n_neighbors,
                    )
                )
    return specs


def build_model(spec: PLSDASpec, seed: int) -> Pipeline:
    if spec.classifier == "logreg":
        clf = LogisticRegression(
            C=float(spec.c_value or 1.0),
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    elif spec.classifier == "rbf_svc":
        clf = SVC(
            C=float(spec.c_value or 1.0),
            gamma="scale",
            class_weight="balanced",
            decision_function_shape="ovr",
            random_state=seed,
        )
    elif spec.classifier == "lda":
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    elif spec.classifier == "gnb":
        clf = GaussianNB()
    elif spec.classifier == "knn":
        clf = KNeighborsClassifier(n_neighbors=int(spec.n_neighbors or 9), weights="distance")
    else:
        raise ValueError(f"Unknown classifier: {spec.classifier}")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("plsda", PLSDATransformer(n_components=spec.n_components)),
            ("classifier", clf),
        ]
    )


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


def selected_indices(scores: np.ndarray, top_k: int) -> np.ndarray:
    top_k = min(int(top_k), len(scores))
    return np.argsort(scores)[::-1][:top_k]


def candidate_predictions(predictions: list[np.ndarray], val_scores: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "hard_all": hard_vote(predictions),
        "weighted_all": weighted_label_vote(predictions, np.maximum(0.0, val_scores - 1.0 / 3.0)),
    }
    for top_k in [3, 5, 7, 9, 13, 21]:
        if len(predictions) < top_k:
            continue
        idx = selected_indices(val_scores, top_k)
        weights = np.maximum(0.0, val_scores[idx] - 1.0 / 3.0)
        out[f"hard_val_top{top_k}"] = hard_vote([predictions[i] for i in idx])
        out[f"weighted_val_top{top_k}"] = weighted_label_vote([predictions[i] for i in idx], weights)
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    specs: list[PLSDASpec],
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

    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    val_preds: list[np.ndarray] = []
    test_preds: list[np.ndarray] = []
    member_rows: list[dict[str, object]] = []
    for spec_idx, spec in enumerate(specs):
        seed = int(args.seed) + fold * 10000 + spec_idx
        model = build_model(spec, seed)
        model.fit(X_train, y_train)
        pred_val = np.asarray(model.predict(X_val), dtype=int).ravel()
        val_preds.append(pred_val)

        refit = clone(model)
        refit.fit(X_fit, y_fit)
        pred_test = np.asarray(refit.predict(X_test), dtype=int).ravel()
        test_preds.append(pred_test)
        member_rows.append(
            {
                "fold": fold,
                "model": f"member_{spec.name}",
                "member": spec.name,
                **{f"val_{key}": value for key, value in metrics(y_val, pred_val).items()},
                **{f"test_{key}": value for key, value in metrics(y_test, pred_test).items()},
            }
        )

    val_scores = np.asarray([metrics(y_val, pred)[args.selection_metric] for pred in val_preds], dtype=float)
    val_candidates = candidate_predictions(val_preds, val_scores)
    test_candidates = candidate_predictions(test_preds, val_scores)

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
    specs = specs_from_args(args)
    if not specs:
        raise ValueError("No PLS-DA specs selected.")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in range(1, int(args.n_folds) + 1):
        print(f"Evaluating PLS-DA fold {fold}/{args.n_folds} ...", flush=True)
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
        "selection_metric": args.selection_metric,
        "best_by_validation": summary.iloc[0].to_dict(),
        "best_observed_test": summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict(),
        "strict_selection_note": "Use best_by_validation for validation-selected reporting. best_observed_test is exploratory.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "predictions_csv": str(output_dir / "predictions_and_member_rows.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPLS-DA summary:")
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
