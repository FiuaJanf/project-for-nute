"""Optimize group-level true nitrogen low/medium/high classification.

This experiment predicts measured leaf nitrogen concentration tertiles after
aggregating all available view/plant image features for the same
plot_id + rep + nitrogen group. It keeps the existing fixed 75/15/10 five-fold
group split and selects the official candidate by validation macro-F1.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import CLASS_NAMES, concentration_to_level, thresholds_from_train


DEFAULT_SPLITS = "outputs/splits/leaf_nitrogen_concentration_75_15_10"
DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/group_true_level_optimization"
DEFAULT_GROUP_FEATURES = {
    "all_views_all_features": (
        "outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/"
        "feature_all/fold_1/group_features.csv"
    ),
    "all_views_color_texture": (
        "outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/"
        "feature_color_texture/fold_1/group_features.csv"
    ),
}


@dataclass(frozen=True)
class CandidateSpec:
    source: str
    selector: str
    model: str

    @property
    def name(self) -> str:
        return f"{self.source}__{self.selector}__{self.model}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def load_feature_sources() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for name, path in DEFAULT_GROUP_FEATURES.items():
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing group feature file: {csv_path}. Run run_group_aggregate_folds.py first."
            )
        df = pd.read_csv(csv_path)
        if "target" not in df.columns or "group_plot_rep_n" not in df.columns:
            raise ValueError(f"{csv_path} must contain target and group_plot_rep_n columns.")
        frames[name] = df.dropna(subset=["target"]).reset_index(drop=True)
    return frames


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [col for col in df.columns if "__f_" in col]
    if not cols:
        raise ValueError("No aggregate image feature columns found.")
    return cols


def selector_k(selector: str, n_features: int) -> int | None:
    if selector == "none":
        return None
    if not selector.startswith("f"):
        raise ValueError(f"Unknown selector: {selector}")
    return max(1, min(int(selector[1:]), n_features))


def build_model(model_name: str, seed: int) -> object:
    if model_name == "svc_c05":
        return SVC(C=0.5, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_c1":
        return SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_c2":
        return SVC(C=2.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "svc_c5":
        return SVC(C=5.0, gamma="scale", class_weight="balanced", random_state=seed)
    if model_name == "cal_svc_c1":
        return CalibratedClassifierCV(
            SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
            cv=3,
            method="isotonic",
        )
    if model_name == "logistic_c03":
        return LogisticRegression(C=0.3, class_weight="balanced", max_iter=3000, random_state=seed)
    if model_name == "logistic_c1":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    if model_name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=320,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=320,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
    if model_name == "gb_depth1":
        return GradientBoostingClassifier(
            n_estimators=220,
            learning_rate=0.035,
            max_depth=1,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=seed,
        )
    if model_name == "gb_depth2":
        return GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")


def needs_scaling(model_name: str) -> bool:
    return model_name.startswith(("svc", "cal_svc", "logistic"))


def make_pipeline(model_name: str, selector: str, n_features: int, seed: int) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    k = selector_k(selector, n_features)
    if k is not None:
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
    if needs_scaling(model_name):
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", build_model(model_name, seed)))
    return Pipeline(steps)


def candidate_specs() -> list[CandidateSpec]:
    models = [
        "svc_c05",
        "svc_c1",
        "svc_c2",
        "svc_c5",
        "cal_svc_c1",
        "logistic_c03",
        "logistic_c1",
        "extra_trees",
        "random_forest",
        "gb_depth1",
        "gb_depth2",
    ]
    specs: list[CandidateSpec] = []
    for source in DEFAULT_GROUP_FEATURES:
        for model in models:
            if model.startswith(("svc", "cal_svc")):
                selectors = ["f40", "f80", "f120", "f200", "f320"]
            elif model.startswith("logistic"):
                selectors = ["f80", "f200", "f320", "none"]
            elif model.startswith("gb"):
                selectors = ["f80", "f200", "none"]
            else:
                selectors = ["f80", "f200", "f320", "none"]
            specs.extend(CandidateSpec(source, selector, model) for selector in selectors)
    return specs


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def summarize(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    mean = (
        df.groupby(["source", "selector", "model"], as_index=False)[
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
    std = (
        df.groupby(["source", "selector", "model"], as_index=False)[
            ["test_accuracy", "test_balanced_accuracy", "test_macro_f1"]
        ]
        .std()
        .rename(
            columns={
                "test_accuracy": "test_accuracy_std",
                "test_balanced_accuracy": "test_balanced_accuracy_std",
                "test_macro_f1": "test_macro_f1_std",
            }
        )
    )
    return mean.merge(std, on=["source", "selector", "model"], how="left").sort_values(
        ["val_macro_f1", "test_macro_f1"], ascending=False
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    args.label_mode = "quantile"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = load_feature_sources()
    specs = candidate_specs()
    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    for spec_idx, spec in enumerate(specs, start=1):
        df = frames[spec.source]
        cols = feature_columns(df)
        X = df[cols]
        y_reg = df["target"].astype(float).to_numpy()
        print(f"[{spec_idx}/{len(specs)}] {spec.name} features={len(cols)}")

        for fold in range(1, args.n_folds + 1):
            split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
            train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
            thresholds = thresholds_from_train(y_reg[train_idx], args)
            y_train = concentration_to_level(y_reg[train_idx], *thresholds)
            y_val = concentration_to_level(y_reg[val_idx], *thresholds)
            y_test = concentration_to_level(y_reg[test_idx], *thresholds)

            model = make_pipeline(spec.model, spec.selector, len(cols), args.seed + fold * 100 + spec_idx)
            fitted = clone(model)
            fitted.fit(X.iloc[train_idx], y_train)
            pred_val = fitted.predict(X.iloc[val_idx])
            pred_test = fitted.predict(X.iloc[test_idx])
            val_metrics = evaluate_labels(y_val, pred_val)
            test_metrics = evaluate_labels(y_test, pred_test)

            fold_rows.append(
                {
                    "source": spec.source,
                    "selector": spec.selector,
                    "model": spec.model,
                    "fold": fold,
                    "features": len(cols),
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
                            "source": spec.source,
                            "selector": spec.selector,
                            "model": spec.model,
                            "fold": fold,
                            "true_level": CLASS_NAMES[true_idx],
                            "pred_level": CLASS_NAMES[pred_idx],
                            "count": int(cm[true_idx, pred_idx]),
                        }
                    )

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows).reset_index(drop=True)
    confusion = pd.DataFrame(confusion_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "candidate_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    best = summary.iloc[0].to_dict()
    final_df = frames[str(best["source"])]
    final_cols = feature_columns(final_df)
    final_y_reg = final_df["target"].astype(float).to_numpy()
    final_thresholds = thresholds_from_train(final_y_reg, args)
    final_y = concentration_to_level(final_y_reg, *final_thresholds)
    final_model = make_pipeline(str(best["model"]), str(best["selector"]), len(final_cols), args.seed)
    final_model.fit(final_df[final_cols], final_y)
    joblib.dump(
        {
            "model": final_model,
            "feature_cols": final_cols,
            "target_column": "Leaf nitrogen concentration",
            "label_mode": "quantile_group_aggregate",
            "class_names": CLASS_NAMES,
            "thresholds": [float(final_thresholds[0]), float(final_thresholds[1])],
            "best_model": f"{best['source']}__{best['selector']}__{best['model']}",
            "source": str(best["source"]),
            "selection_note": "Group-level model selected by mean validation macro-F1.",
        },
        output_dir / "final_model_bundle.joblib",
    )

    result = {
        "target_column": "Leaf nitrogen concentration",
        "label_mode": "quantile_group_aggregate",
        "rows": int(len(final_df)),
        "searched_candidates": int(len(specs)),
        "best_by_validation": best,
        "final_thresholds": [float(final_thresholds[0]), float(final_thresholds[1])],
        "candidate_summary_csv": str(output_dir / "candidate_summary.csv"),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "model_bundle": str(output_dir / "final_model_bundle.joblib"),
        "selection_note": "Official candidate is selected by validation macro-F1; fixed test metrics are reported after selection.",
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTop group-level candidates:")
    print(
        summary.head(12)[
            ["source", "selector", "model", "val_macro_f1", "test_accuracy", "test_macro_f1"]
        ].round(4).to_string(index=False)
    )
    print("\nSaved:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    parser = build_parser()
    run(parser.parse_args())


if __name__ == "__main__":
    main()
