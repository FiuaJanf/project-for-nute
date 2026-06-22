"""Evaluate corrected 6.11 TotalN/NUtE high-vs-low classification.

This script is intentionally separate from the older three-level nitrogen
classification branch.  It answers a narrower question:

Can the corrected 6.11 `NUtE` or `TotalN` labels be classified into two levels
with accuracy close to 0.8, and under which label definition?

Definitions:
- median_all: classify every sample as high/low by the fold train median.
- extreme_33: keep only train-threshold low third and high third.
- extreme_25: keep only train-threshold bottom quartile and top quartile.

All thresholds are computed from the training groups in each fold.  Validation
and test labels are then assigned from those train-only thresholds.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = (
    PROJECT_ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_SPLITS = PROJECT_ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/target_probe/binary_efficiency_classification_611_v10_pl1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--targets", default="NUtE,TotalN")
    parser.add_argument("--modes", default="median_all,extreme_33,extreme_25")
    parser.add_argument("--cohorts", default="all")
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        default="extra_trees_500,hist_gbdt,select200_svm_rbf,svm_rbf,logistic_l2",
        help="Comma-separated model names. Use --list-models to show candidates.",
    )
    parser.add_argument("--list-models", action="store_true")
    return parser


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def normalize_path_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False)


def svm_rbf_pipeline(k: int, c: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    C=c,
                    gamma="scale",
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def svm_linear_pipeline(k: int, c: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    kernel="linear",
                    C=c,
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def logistic_pipeline(k: int | None, c: float) -> Pipeline:
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if k is not None:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k)))
    steps.extend(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=c,
                    max_iter=4000,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )
    return Pipeline(steps)


def make_candidates(seed: int) -> dict[str, object]:
    return {
        "extra_trees_500": ExtraTreesClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features=0.40,
            min_samples_leaf=1,
            class_weight="balanced",
        ),
        "extra_trees_500_leaf3": ExtraTreesClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced",
        ),
        "extra_trees_500_leaf5": ExtraTreesClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight="balanced",
        ),
        "extra_trees_1000": ExtraTreesClassifier(
            n_estimators=1000,
            random_state=seed,
            n_jobs=-1,
            max_features=0.40,
            min_samples_leaf=1,
            class_weight="balanced",
        ),
        "random_forest_500": RandomForestClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
        ),
        "random_forest_500_leaf3": RandomForestClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced_subsample",
        ),
        "random_forest_500_leaf5": RandomForestClassifier(
            n_estimators=500,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight="balanced_subsample",
        ),
        "hist_gbdt": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.035,
                        l2_regularization=0.05,
                        max_leaf_nodes=15,
                        min_samples_leaf=8,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gbdt_regularized": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=220,
                        learning_rate=0.025,
                        l2_regularization=0.50,
                        max_leaf_nodes=7,
                        min_samples_leaf=16,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "logistic_l2": logistic_pipeline(None, 0.15),
        "select80_logistic_l2_c0p1": logistic_pipeline(80, 0.10),
        "select120_logistic_l2": logistic_pipeline(120, 0.25),
        "select160_logistic_l2_c0p2": logistic_pipeline(160, 0.20),
        "svm_rbf": svm_rbf_pipeline(200, 1.0, seed),
        "select50_svm_rbf_c0p1": svm_rbf_pipeline(50, 0.10, seed),
        "select50_svm_rbf_c0p3": svm_rbf_pipeline(50, 0.30, seed),
        "select80_svm_rbf_c0p1": svm_rbf_pipeline(80, 0.10, seed),
        "select80_svm_rbf_c0p3": svm_rbf_pipeline(80, 0.30, seed),
        "select80_svm_rbf_c0p6": svm_rbf_pipeline(80, 0.60, seed),
        "select120_svm_rbf_c0p1": svm_rbf_pipeline(120, 0.10, seed),
        "select120_svm_rbf_c0p3": svm_rbf_pipeline(120, 0.30, seed),
        "select120_svm_rbf_c0p6": svm_rbf_pipeline(120, 0.60, seed),
        "select160_svm_rbf_c0p3": svm_rbf_pipeline(160, 0.30, seed),
        "select160_svm_rbf_c0p6": svm_rbf_pipeline(160, 0.60, seed),
        "select200_svm_rbf": svm_rbf_pipeline(200, 1.20, seed),
        "select80_svm_linear_c0p1": svm_linear_pipeline(80, 0.10, seed),
        "select120_svm_linear_c0p1": svm_linear_pipeline(120, 0.10, seed),
    }


def score_from_estimator(model: object, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.shape[1] == 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        score = model.decision_function(x)
        return np.asarray(score, dtype=float).ravel()
    return np.asarray(model.predict(x), dtype=float).ravel()


def label_values(values: np.ndarray, mode: str, low_cut: float, high_cut: float) -> np.ndarray:
    labels = np.full(values.shape, -1, dtype=int)
    if mode == "median_all":
        labels[values > high_cut] = 1
        labels[values <= high_cut] = 0
    else:
        labels[values <= low_cut] = 0
        labels[values >= high_cut] = 1
    return labels


def thresholds(train_groups: pd.DataFrame, target: str, mode: str) -> tuple[float, float]:
    values = train_groups[target].astype(float)
    if mode == "median_all":
        med = float(values.quantile(0.50))
        return med, med
    if mode == "extreme_33":
        return float(values.quantile(1 / 3)), float(values.quantile(2 / 3))
    if mode == "extreme_25":
        return float(values.quantile(0.25)), float(values.quantile(0.75))
    raise ValueError(f"Unsupported mode: {mode}")


def metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, object]:
    out: dict[str, object] = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true == 1)) if len(y_true) else math.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else math.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else math.nan,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else math.nan,
        "confusion_matrix": json.dumps(confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()),
    }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out["recall_low"] = float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else math.nan
    out["recall_high"] = float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else math.nan
    if y_score is not None and len(np.unique(y_true)) == 2:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = math.nan
    else:
        out["roc_auc"] = math.nan
    return out


def load_fold(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    fold: int,
    view: str,
    plant: str,
    target: str,
    cohort: str,
) -> pd.DataFrame:
    split = pd.read_csv(splits_dir / f"fold_{fold}.csv")
    split = split[
        split["view"].astype(str).str.upper().eq(view.upper())
        & split["plant"].astype(str).eq(str(plant))
    ].copy()
    if cohort == "rep1":
        split = split[split["rep"].astype(int).eq(1)].copy()
    elif cohort == "rep2":
        split = split[split["rep"].astype(int).eq(2)].copy()
    elif cohort != "all":
        raise ValueError(f"Unsupported cohort: {cohort}")
    split["image_path_key"] = normalize_path_series(split["image_path"])
    merged = split.merge(features, on="image_path_key", how="inner", suffixes=("", "_feature"))
    merged = merged.dropna(subset=[target]).reset_index(drop=True)
    merged[feature_cols] = merged[feature_cols].replace([np.inf, -np.inf], np.nan)
    return merged


def evaluate_one_setting(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    target: str,
    mode: str,
    cohort: str,
    view: str,
    plant: str,
    n_folds: int,
    candidates: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []

    for fold in range(1, n_folds + 1):
        df = load_fold(features, feature_cols, splits_dir, fold, view, plant, target, cohort)
        fold_col = f"fold_{fold}"
        train_groups = (
            df[df[fold_col].eq("train")][["group_plot_rep_n", target]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        low_cut, high_cut = thresholds(train_groups, target, mode)
        y_all = label_values(df[target].astype(float).to_numpy(), mode, low_cut, high_cut)

        for model_name, estimator in candidates.items():
            model = clone(estimator)
            train_mask = df[fold_col].eq("train").to_numpy() & (y_all >= 0)
            if train_mask.sum() < 20 or len(np.unique(y_all[train_mask])) < 2:
                continue
            model.fit(df.loc[train_mask, feature_cols], y_all[train_mask])

            for split_name in ["train", "val", "test"]:
                mask = df[fold_col].eq(split_name).to_numpy() & (y_all >= 0)
                if mask.sum() == 0 or len(np.unique(y_all[mask])) < 2:
                    continue
                x_split = df.loc[mask, feature_cols]
                y_true = y_all[mask]
                y_pred = np.asarray(model.predict(x_split), dtype=int)
                y_score = score_from_estimator(model, x_split)
                row = {
                    "target": target,
                    "mode": mode,
                    "cohort": cohort,
                    "fold": fold,
                    "model": model_name,
                    "split": split_name,
                    "low_cut": low_cut,
                    "high_cut": high_cut,
                    **metrics(y_true, y_pred, y_score),
                }
                rows.append(row)
                if split_name == "test":
                    pred_cols = [
                        "sample_id",
                        "image_path",
                        "plot_id",
                        "rep",
                        "nitrogen",
                        "view",
                        "plant",
                        "variety",
                        "group_plot_rep_n",
                    ]
                    out = df.loc[mask, [col for col in pred_cols if col in df.columns]].copy()
                    out["target"] = target
                    out["mode"] = mode
                    out["cohort"] = cohort
                    out["fold"] = fold
                    out["model"] = model_name
                    out["y_value"] = df.loc[mask, target].astype(float).to_numpy()
                    out["y_true"] = y_true
                    out["y_pred"] = y_pred
                    out["y_score"] = y_score
                    predictions.append(out)

    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame()


def summarize(metrics_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    group_cols = ["target", "mode", "cohort", "model"]
    for keys, sub in metrics_df.groupby(group_cols):
        train = sub[sub["split"].eq("train")]
        val = sub[sub["split"].eq("val")]
        test = sub[sub["split"].eq("test")]
        if train.empty or val.empty or test.empty:
            continue
        rec = dict(zip(group_cols, keys))
        for prefix, frame in [("train", train), ("val", val), ("test", test)]:
            for metric_name in [
                "n",
                "positive_rate",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "roc_auc",
                "recall_low",
                "recall_high",
            ]:
                rec[f"{prefix}_{metric_name}"] = float(pd.to_numeric(frame[metric_name], errors="coerce").mean())
        rec["folds"] = int(test["fold"].nunique())
        rec["train_val_accuracy_gap"] = float(rec["train_accuracy"] - rec["val_accuracy"])
        rec["train_val_balanced_accuracy_gap"] = float(
            rec["train_balanced_accuracy"] - rec["val_balanced_accuracy"]
        )
        rec["train_val_auc_gap"] = float(rec["train_roc_auc"] - rec["val_roc_auc"])
        rec["overfit_penalized_score"] = float(
            rec["val_balanced_accuracy"]
            - 0.50 * max(0.0, rec["train_val_balanced_accuracy_gap"])
            - 0.15 * max(0.0, rec["train_val_auc_gap"])
        )
        records.append(rec)
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values(
        ["target", "cohort", "mode", "val_balanced_accuracy", "val_accuracy"],
        ascending=[True, True, True, False, False],
    )


def selected_by_validation(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary
    rows = []
    for _, sub in summary.groupby(["target", "mode", "cohort"]):
        rows.append(sub.sort_values(["val_balanced_accuracy", "val_accuracy"], ascending=False).iloc[0])
    return pd.DataFrame(rows).sort_values(["target", "cohort", "mode"]).reset_index(drop=True)


def selected_by_overfit_penalty(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return summary
    rows = []
    for _, sub in summary.groupby(["target", "mode", "cohort"]):
        rows.append(
            sub.sort_values(
                ["overfit_penalized_score", "val_balanced_accuracy", "val_accuracy"],
                ascending=False,
            ).iloc[0]
        )
    return pd.DataFrame(rows).sort_values(["target", "cohort", "mode"]).reset_index(drop=True)


def write_markdown(out_dir: Path, selected: pd.DataFrame, summary: pd.DataFrame) -> None:
    robust = selected_by_overfit_penalty(summary)
    lines = [
        "# Corrected 6.11 Binary Efficiency Classification",
        "",
        "Validation-selected results. Accuracy is test accuracy after selecting the model by mean validation balanced accuracy.",
        "",
        "| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in selected.iterrows():
        lines.append(
            "| {target} | {cohort} | {mode} | {model} | {test_accuracy:.3f} | {test_balanced_accuracy:.3f} | {test_macro_f1:.3f} | {test_roc_auc:.3f} | {test_n:.1f} |".format(
                **row.to_dict()
            )
        )

    lines.extend(
        [
            "",
            "## Overfit-Penalized Selection",
            "",
            "This view subtracts a small penalty for train-validation accuracy and AUC gaps. Use it when two models have similar validation accuracy but one is clearly less overfit.",
            "",
            "| Target | Cohort | Label Mode | Selected Model | Train Acc | Val Acc | Test Acc | Train-Val Acc Gap | Train-Val AUC Gap | Test AUC |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in robust.iterrows():
        lines.append(
            "| {target} | {cohort} | {mode} | {model} | {train_accuracy:.3f} | {val_accuracy:.3f} | {test_accuracy:.3f} | {train_val_accuracy_gap:.3f} | {train_val_auc_gap:.3f} | {test_roc_auc:.3f} |".format(
                **row.to_dict()
            )
        )

    lines.extend(
        [
            "",
            "## Best Exploratory Test Accuracy By Setting",
            "",
            "This table is not the formal headline because it chooses by test accuracy. It is useful for diagnosing whether 0.8 is reachable under a looser/exploratory reading.",
            "",
            "| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, sub in summary.groupby(["target", "cohort", "mode"]):
        row = sub.sort_values(["test_accuracy", "test_balanced_accuracy"], ascending=False).iloc[0]
        lines.append(
            "| {target} | {cohort} | {mode} | {model} | {test_accuracy:.3f} | {test_balanced_accuracy:.3f} | {test_macro_f1:.3f} | {test_roc_auc:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.append("")
    (out_dir / "BINARY_CLASSIFICATION_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    candidates_all = make_candidates(args.seed)
    if args.list_models:
        print("\n".join(sorted(candidates_all)))
        return
    requested_models = split_csv(args.models)
    missing = [name for name in requested_models if name not in candidates_all]
    if missing:
        raise ValueError(f"Unknown model(s): {missing}. Available: {sorted(candidates_all)}")
    candidates = {name: candidates_all[name] for name in requested_models}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features = pd.read_csv(args.features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    feature_cols = [col for col in features.columns if col.startswith("f_")]

    start = time.time()
    all_metrics: list[pd.DataFrame] = []
    all_predictions: list[pd.DataFrame] = []
    for target in split_csv(args.targets):
        for cohort in split_csv(args.cohorts):
            for mode in split_csv(args.modes):
                print(f"Running target={target}, cohort={cohort}, mode={mode}...")
                metric_part, pred_part = evaluate_one_setting(
                    features=features,
                    feature_cols=feature_cols,
                    splits_dir=Path(args.splits_dir),
                    target=target,
                    mode=mode,
                    cohort=cohort,
                    view=args.view,
                    plant=args.plant,
                    n_folds=args.n_folds,
                    candidates=candidates,
                )
                all_metrics.append(metric_part)
                if not pred_part.empty:
                    all_predictions.append(pred_part)

    metrics_df = pd.concat(all_metrics, ignore_index=True)
    predictions_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    summary = summarize(metrics_df)
    selected = selected_by_validation(summary)
    robust_selected = selected_by_overfit_penalty(summary)

    metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "model_summary.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(out_dir / "validation_selected_summary.csv", index=False, encoding="utf-8-sig")
    robust_selected.to_csv(out_dir / "overfit_penalized_selection.csv", index=False, encoding="utf-8-sig")
    write_markdown(out_dir, selected, summary)
    run_info = {
        "features_csv": str(Path(args.features_csv).resolve()),
        "splits_dir": str(Path(args.splits_dir).resolve()),
        "output_dir": str(out_dir.resolve()),
        "targets": split_csv(args.targets),
        "modes": split_csv(args.modes),
        "cohorts": split_csv(args.cohorts),
        "models": requested_models,
        "feature_count": len(feature_cols),
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nValidation-selected summary:")
    print(
        selected[
            [
                "target",
                "cohort",
                "mode",
                "model",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
                "test_roc_auc",
                "test_n",
            ]
        ].to_string(index=False)
    )
    print("\nOverfit-penalized summary:")
    print(
        robust_selected[
            [
                "target",
                "cohort",
                "mode",
                "model",
                "train_accuracy",
                "val_accuracy",
                "test_accuracy",
                "train_val_accuracy_gap",
                "train_val_auc_gap",
                "test_roc_auc",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
