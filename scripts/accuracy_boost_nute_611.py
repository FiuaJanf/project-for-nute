"""Exploratory NUtE high/low accuracy-boost experiments for 6.11 corrected data.

All outputs are written under outputs/accuracy_boost_611.  This script does not
modify the formal target_probe results, final models, demo, or PPT files.

The goal is not to replace the current official result.  It asks whether extra
model search, feature selection, extreme screening, selective prediction, and
diagnostics produce a stable improvement over the corrected 6.11 high/low
screening baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_binary_efficiency_classification import (  # noqa: E402
    label_values,
    load_fold,
    normalize_path_series,
    score_from_estimator,
    thresholds,
)


DEFAULT_FEATURES = (
    ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_SPLITS = ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_BASELINE_PRED = (
    ROOT
    / "outputs/target_probe/binary_nute_611_v10_pl1_overfit_control"
    / "overfit_control_train_val_test_predictions.csv"
)
DEFAULT_OUT = ROOT / "outputs/accuracy_boost_611"
TARGET = "NUtE"
VIEW = "V10"
PLANT = "1"
N_FOLDS = 5
SEED = 611


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--baseline-predictions", default=str(DEFAULT_BASELINE_PRED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true", help="Run a smaller smoke-test candidate set.")
    parser.add_argument("--skip-group-aggregation", action="store_true")
    parser.add_argument("--summary-only", action="store_true", help="Reuse existing CSV outputs and regenerate summaries only.")
    return parser.parse_args()


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": out_dir,
        "baseline": out_dir / "00_baseline_recheck",
        "model_search": out_dir / "01_model_search",
        "feature_selection": out_dir / "02_feature_selection",
        "extreme": out_dir / "03_extreme_screening",
        "selective": out_dir / "04_selective_prediction",
        "group": out_dir / "05_group_aggregation",
        "figures": out_dir / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def read_features(features_csv: Path) -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    feature_cols = [col for col in features.columns if col.startswith("f_")]
    features[feature_cols] = features[feature_cols].replace([np.inf, -np.inf], np.nan)
    return features, feature_cols


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return math.nan
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return math.nan


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]) if len(y_true) else np.array([[0, 0], [0, 0]])
    out = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true == 1)) if len(y_true) else math.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else math.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if len(y_true) else math.nan,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else math.nan,
        "roc_auc": safe_auc(y_true, y_score) if y_score is not None else math.nan,
        "confusion_matrix": json.dumps(cm.tolist()),
        "recall_low": float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else math.nan,
        "recall_high": float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else math.nan,
    }
    return out


def auc_gap(train_auc: float, val_auc: float) -> float:
    if math.isnan(train_auc) or math.isnan(val_auc):
        return math.nan
    return float(train_auc - val_auc)


def score_confidence(score: pd.Series | np.ndarray) -> pd.Series:
    s = pd.Series(score, dtype=float)
    if s.dropna().between(0, 1).all():
        return (s - 0.5).abs()
    return s.abs()


def get_cutoffs(train_groups: pd.DataFrame, target: str, task: str) -> tuple[float, float, float]:
    """Return low_cut, high_cut, intended total retained coverage."""
    values = train_groups[target].astype(float)
    if task == "median_all":
        med = float(values.quantile(0.50))
        return med, med, 1.0
    if task.startswith("tail"):
        per_tail = float(task.replace("tail", "")) / 100.0
        low_q = per_tail
        high_q = 1.0 - per_tail
        return float(values.quantile(low_q)), float(values.quantile(high_q)), float(min(1.0, 2 * per_tail))
    raise ValueError(f"Unsupported task: {task}")


def label_for_task(values: np.ndarray, low_cut: float, high_cut: float, task: str) -> np.ndarray:
    if task == "median_all":
        return label_values(values, "median_all", low_cut, high_cut)
    labels = np.full(values.shape, -1, dtype=int)
    labels[values <= low_cut] = 0
    labels[values >= high_cut] = 1
    return labels


def split_leakage(df: pd.DataFrame, fold_col: str) -> int:
    sets: dict[str, set[str]] = {}
    for split in ["train", "val", "test"]:
        sets[split] = set(df[df[fold_col].eq(split)]["group_plot_rep_n"].astype(str))
    return len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])


def pipeline_logistic(k: int | None, c: float = 0.2) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.extend(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=c, class_weight="balanced", max_iter=5000, solver="lbfgs")),
        ]
    )
    return Pipeline(steps)


def pipeline_svm_linear(k: int | None, c: float, seed: int) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.extend(
        [
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="linear", C=c, class_weight="balanced", probability=True, random_state=seed)),
        ]
    )
    return Pipeline(steps)


def pipeline_svm_rbf(k: int | None, c: float, seed: int) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    steps.extend(
        [
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=c, gamma="scale", class_weight="balanced", probability=True, random_state=seed)),
        ]
    )
    return Pipeline(steps)


def pipeline_linear_svc(k: int, c: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=k)),
            ("scaler", StandardScaler()),
            (
                "model",
                CalibratedClassifierCV(
                    LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=8000),
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


def pipeline_ridge(k: int, alpha: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=k)),
            ("scaler", StandardScaler()),
            ("model", RidgeClassifier(alpha=alpha, class_weight="balanced")),
        ]
    )


def pipeline_pca_logistic(n_components: int, c: float) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, random_state=SEED)),
            ("model", LogisticRegression(C=c, class_weight="balanced", max_iter=5000)),
        ]
    )


def model_candidates(seed: int, quick: bool = False) -> tuple[dict[str, object], list[str]]:
    candidates: dict[str, object] = {
        "baseline_select80_svm_linear_c0p1": pipeline_svm_linear(80, 0.10, seed),
        "select50_svm_linear_c0p1": pipeline_svm_linear(50, 0.10, seed),
        "select120_svm_linear_c0p1": pipeline_svm_linear(120, 0.10, seed),
        "select200_svm_linear_c0p05": pipeline_svm_linear(200, 0.05, seed),
        "select80_svm_rbf_c0p1": pipeline_svm_rbf(80, 0.10, seed),
        "select120_svm_rbf_c0p3": pipeline_svm_rbf(120, 0.30, seed),
        "select80_logistic_c0p1": pipeline_logistic(80, 0.10),
        "select120_logistic_c0p2": pipeline_logistic(120, 0.20),
        "select200_logistic_c0p2": pipeline_logistic(200, 0.20),
        "select80_linear_svc_c0p05_cal": pipeline_linear_svc(80, 0.05, seed),
        "select120_linear_svc_c0p1_cal": pipeline_linear_svc(120, 0.10, seed),
        "select120_ridge_alpha1": pipeline_ridge(120, 1.0),
        "extra_trees_500_mf_sqrt_leaf1": ExtraTreesClassifier(
            n_estimators=500, max_features="sqrt", min_samples_leaf=1, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "extra_trees_800_mf040_leaf1": ExtraTreesClassifier(
            n_estimators=800, max_features=0.40, min_samples_leaf=1, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "extra_trees_800_mf025_leaf3": ExtraTreesClassifier(
            n_estimators=800, max_features=0.25, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "random_forest_600_sqrt_leaf1": RandomForestClassifier(
            n_estimators=600, max_features="sqrt", min_samples_leaf=1, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "random_forest_600_sqrt_leaf3": RandomForestClassifier(
            n_estimators=600, max_features="sqrt", min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        ),
        "hist_gbdt_lr025_leaf15": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.025,
                        l2_regularization=0.20,
                        max_leaf_nodes=15,
                        min_samples_leaf=12,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gbdt_lr015_leaf7": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=260,
                        learning_rate=0.015,
                        l2_regularization=0.80,
                        max_leaf_nodes=7,
                        min_samples_leaf=18,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "gradient_boosting_shallow": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingClassifier(
                        n_estimators=180,
                        learning_rate=0.035,
                        max_depth=2,
                        min_samples_leaf=12,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }
    skipped: list[str] = []
    if not quick:
        candidates.update(
            {
                "select300_logistic_c0p15": pipeline_logistic(300, 0.15),
                "select300_svm_linear_c0p05": pipeline_svm_linear(300, 0.05, seed),
                "pca50_logistic_c0p2": pipeline_pca_logistic(50, 0.20),
                "pca100_logistic_c0p2": pipeline_pca_logistic(100, 0.20),
            }
        )
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        candidates["lightgbm_small_regularized"] = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.025,
            num_leaves=15,
            min_child_samples=18,
            subsample=0.85,
            colsample_bytree=0.65,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        skipped.append(f"LightGBM skipped: {exc}")
    try:
        from xgboost import XGBClassifier  # type: ignore

        candidates["xgboost_small_regularized"] = XGBClassifier(
            n_estimators=220,
            learning_rate=0.025,
            max_depth=3,
            subsample=0.85,
            colsample_bytree=0.65,
            reg_lambda=1.5,
            reg_alpha=0.05,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        skipped.append(f"XGBoost skipped: {exc}")
    try:
        from catboost import CatBoostClassifier  # type: ignore

        candidates["catboost_small_regularized"] = CatBoostClassifier(
            iterations=220,
            learning_rate=0.025,
            depth=3,
            l2_leaf_reg=5.0,
            loss_function="Logloss",
            verbose=False,
            random_seed=seed,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        skipped.append(f"CatBoost skipped: {exc}")
    if quick:
        keep = [
            "baseline_select80_svm_linear_c0p1",
            "select120_svm_linear_c0p1",
            "select120_logistic_c0p2",
            "extra_trees_800_mf025_leaf3",
            "hist_gbdt_lr015_leaf7",
        ]
        candidates = {name: candidates[name] for name in keep if name in candidates}
    return candidates, skipped


def evaluate_candidates(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    candidates: dict[str, object],
    task: str = "median_all",
    feature_method: str = "full_701",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    prediction_parts: list[pd.DataFrame] = []
    for fold in range(1, N_FOLDS + 1):
        df = load_fold(features, feature_cols, splits_dir, fold, VIEW, PLANT, TARGET, "all")
        fold_col = f"fold_{fold}"
        train_groups = (
            df[df[fold_col].eq("train")][["group_plot_rep_n", TARGET]]
            .drop_duplicates("group_plot_rep_n")
            .reset_index(drop=True)
        )
        low_cut, high_cut, intended_coverage = get_cutoffs(train_groups, TARGET, task)
        y_all = label_for_task(df[TARGET].astype(float).to_numpy(), low_cut, high_cut, task)
        leak = split_leakage(df[df[fold_col].isin(["train", "val", "test"])], fold_col)

        for model_name, estimator in candidates.items():
            model = clone(estimator)
            train_mask = df[fold_col].eq("train").to_numpy() & (y_all >= 0)
            if train_mask.sum() < 20 or len(np.unique(y_all[train_mask])) < 2:
                continue
            start = time.perf_counter()
            model.fit(df.loc[train_mask, feature_cols], y_all[train_mask])
            fit_seconds = time.perf_counter() - start
            for split_name in ["train", "val", "test"]:
                mask = df[fold_col].eq(split_name).to_numpy() & (y_all >= 0)
                if mask.sum() == 0 or len(np.unique(y_all[mask])) < 2:
                    continue
                x_split = df.loc[mask, feature_cols]
                y_true = y_all[mask]
                y_pred = np.asarray(model.predict(x_split), dtype=int)
                y_score = score_from_estimator(model, x_split)
                row = {
                    "task": task,
                    "intended_coverage": intended_coverage,
                    "feature_method": feature_method,
                    "feature_count": len(feature_cols),
                    "fold": fold,
                    "model": model_name,
                    "split": split_name,
                    "low_cut": low_cut,
                    "high_cut": high_cut,
                    "leaking_group_count": leak,
                    "fit_seconds": fit_seconds,
                    "params": repr(estimator)[:700],
                    **metric_dict(y_true, y_pred, y_score),
                }
                rows.append(row)
                if split_name in ["train", "val", "test"]:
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
                    pred = df.loc[mask, [col for col in pred_cols if col in df.columns]].copy()
                    pred["task"] = task
                    pred["feature_method"] = feature_method
                    pred["fold"] = fold
                    pred["model"] = model_name
                    pred["split"] = split_name
                    pred["NUtE"] = df.loc[mask, TARGET].astype(float).to_numpy()
                    pred["low_cut"] = low_cut
                    pred["high_cut"] = high_cut
                    pred["y_true"] = y_true
                    pred["y_pred"] = y_pred
                    pred["y_score"] = y_score
                    pred["confidence"] = score_confidence(y_score).to_numpy()
                    prediction_parts.append(pred)
            print(f"{feature_method} {task} fold {fold} {model_name} done")
    metrics_df = pd.DataFrame(rows)
    predictions = pd.concat(prediction_parts, ignore_index=True) if prediction_parts else pd.DataFrame()
    return metrics_df, predictions


def summarize_model_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    group_cols = ["task", "feature_method", "feature_count", "model"]
    for keys, sub in metrics_df.groupby(group_cols, dropna=False):
        rec = dict(zip(group_cols, keys))
        rec["folds"] = int(sub["fold"].nunique())
        rec["leaking_group_count"] = int(pd.to_numeric(sub["leaking_group_count"], errors="coerce").fillna(0).sum())
        params = sub["params"].dropna()
        rec["params"] = params.iloc[0] if not params.empty else ""
        for split_name in ["train", "val", "test"]:
            part = sub[sub["split"].eq(split_name)]
            for metric in [
                "n",
                "positive_rate",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "roc_auc",
                "recall_low",
                "recall_high",
            ]:
                rec[f"{split_name}_{metric}"] = float(pd.to_numeric(part[metric], errors="coerce").mean())
        rec["train_val_auc_gap"] = auc_gap(rec["train_roc_auc"], rec["val_roc_auc"])
        rec["train_test_auc_gap"] = auc_gap(rec["train_roc_auc"], rec["test_roc_auc"])
        rec["notes"] = "exploratory; selected by validation only"
        records.append(rec)
    out = pd.DataFrame(records)
    if out.empty:
        return out
    return out.sort_values(
        ["task", "val_roc_auc", "val_balanced_accuracy", "val_accuracy", "train_val_auc_gap"],
        ascending=[True, False, False, False, True],
    )


def choose_best(summary: pd.DataFrame, task: str = "median_all") -> pd.Series:
    sub = summary[summary["task"].eq(task)].copy()
    if sub.empty:
        raise RuntimeError(f"No candidates for task {task}")
    sub["gap_for_sort"] = pd.to_numeric(sub["train_val_auc_gap"], errors="coerce").fillna(999)
    eligible = sub[sub["gap_for_sort"].le(0.15)].copy()
    if eligible.empty:
        eligible = sub
    return eligible.sort_values(
        ["val_roc_auc", "val_balanced_accuracy", "val_accuracy", "gap_for_sort"],
        ascending=[False, False, False, True],
    ).iloc[0]


def baseline_recheck(pred_path: Path, out_dir: Path, splits_dir: Path) -> dict[str, Any]:
    pred = pd.read_csv(pred_path)
    pred = pred[pred["mode"].eq("median_all") & pred["model"].eq("select80_svm_linear_c0p1")].copy()
    if pred.empty:
        raise RuntimeError("Baseline predictions missing median_all select80_svm_linear_c0p1 rows.")
    rows: list[dict[str, Any]] = []
    for split, part in pred.groupby("split"):
        rows.append({"split": split, **metric_dict(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy())})
    split_metrics = pd.DataFrame(rows).sort_values("split")

    fold_rows = []
    for (fold, split), part in pred.groupby(["fold", "split"]):
        fold_rows.append(
            {
                "fold": int(fold),
                "split": split,
                **metric_dict(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy()),
            }
        )
    fold_metrics = pd.DataFrame(fold_rows).sort_values(["fold", "split"])

    leak_rows = []
    for fold in range(1, N_FOLDS + 1):
        split_df = pd.read_csv(splits_dir / f"fold_{fold}.csv")
        split_df = split_df[
            split_df["view"].astype(str).str.upper().eq(VIEW)
            & split_df["plant"].astype(str).eq(PLANT)
        ].copy()
        fold_col = f"fold_{fold}"
        leak_rows.append({"fold": fold, "leaking_group_count": split_leakage(split_df, fold_col)})
    leakage = pd.DataFrame(leak_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    split_metrics.to_csv(out_dir / "baseline_split_metrics.csv", index=False, encoding="utf-8-sig")
    fold_metrics.to_csv(out_dir / "baseline_fold_metrics.csv", index=False, encoding="utf-8-sig")
    leakage.to_csv(out_dir / "baseline_leakage_check.csv", index=False, encoding="utf-8-sig")

    test = split_metrics[split_metrics["split"].eq("test")].iloc[0].to_dict()
    train = split_metrics[split_metrics["split"].eq("train")].iloc[0].to_dict()
    val = split_metrics[split_metrics["split"].eq("val")].iloc[0].to_dict()
    result = {
        "input_predictions": str(pred_path.relative_to(ROOT)),
        "test_accuracy": test["accuracy"],
        "test_balanced_accuracy": test["balanced_accuracy"],
        "test_auc": test["roc_auc"],
        "train_auc": train["roc_auc"],
        "val_auc": val["roc_auc"],
        "train_val_auc_gap": auc_gap(train["roc_auc"], val["roc_auc"]),
        "leaking_group_count": int(leakage["leaking_group_count"].sum()),
        "test_confusion_matrix": test["confusion_matrix"],
    }
    (out_dir / "baseline_recheck_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if abs(float(result["test_accuracy"]) - 0.687) > 0.025:
        raise RuntimeError(f"Baseline test accuracy differs materially from expected 0.687: {result['test_accuracy']}")
    return result


def run_feature_selection(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    out_dir: Path,
    seed: int,
    quick: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    candidates: dict[str, object] = {
        "full_select80_svm_linear": pipeline_svm_linear(80, 0.10, seed),
        "top50_svm_linear": pipeline_svm_linear(50, 0.10, seed),
        "top100_svm_linear": pipeline_svm_linear(100, 0.10, seed),
        "top200_svm_linear": pipeline_svm_linear(200, 0.08, seed),
        "top300_svm_linear": pipeline_svm_linear(300, 0.05, seed),
        "top100_logistic": pipeline_logistic(100, 0.15),
        "top200_logistic": pipeline_logistic(200, 0.15),
        "variance_svm_linear": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("variance", VarianceThreshold(1e-8)),
                ("select", SelectKBest(f_classif, k=120)),
                ("scaler", StandardScaler()),
                ("model", SVC(kernel="linear", C=0.10, class_weight="balanced", probability=True, random_state=seed)),
            ]
        ),
        "pca50_logistic": pipeline_pca_logistic(50, 0.20),
        "pca100_logistic": pipeline_pca_logistic(100, 0.20),
    }
    if quick:
        keep = ["full_select80_svm_linear", "top100_svm_linear", "top200_svm_linear", "pca50_logistic"]
        candidates = {name: candidates[name] for name in keep}
    metrics_df, predictions = evaluate_candidates(features, feature_cols, splits_dir, candidates, "median_all", "feature_selection")
    summary = summarize_model_metrics(metrics_df)

    feature_names_by_k: dict[int, str] = {}
    # Top feature names are computed once for transparency only; model selection still occurs within each fold.
    try:
        df = load_fold(features, feature_cols, splits_dir, 1, VIEW, PLANT, TARGET, "all")
        fold_col = "fold_1"
        train_groups = (
            df[df[fold_col].eq("train")][["group_plot_rep_n", TARGET]]
            .drop_duplicates("group_plot_rep_n")
            .reset_index(drop=True)
        )
        low_cut, high_cut, _ = get_cutoffs(train_groups, TARGET, "median_all")
        y = label_for_task(df[TARGET].astype(float).to_numpy(), low_cut, high_cut, "median_all")
        mask = df[fold_col].eq("train").to_numpy() & (y >= 0)
        x = SimpleImputer(strategy="median").fit_transform(df.loc[mask, feature_cols])
        scores, _ = f_classif(x, y[mask])
        order = np.argsort(np.nan_to_num(scores, nan=-np.inf))[::-1]
        for k in [50, 100, 200, 300]:
            feature_names_by_k[k] = ";".join([feature_cols[i] for i in order[: min(k, len(order), 15)]])
    except Exception as exc:
        feature_names_by_k[0] = f"top feature extraction failed: {exc}"
    summary["top_features"] = ""
    for idx, row in summary.iterrows():
        for k in [50, 100, 200, 300]:
            if f"top{k}" in str(row["model"]).lower():
                summary.at[idx, "top_features"] = feature_names_by_k.get(k, "")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_dir / "feature_selection_fold_metrics.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "feature_selection_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "feature_selection_predictions.csv", index=False, encoding="utf-8-sig")
    return summary, predictions


def run_extreme_screening(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    selected_models: dict[str, object],
    out_dir: Path,
) -> pd.DataFrame:
    all_rows: list[pd.DataFrame] = []
    all_preds: list[pd.DataFrame] = []
    for task in ["tail50", "tail40", "tail30", "tail25"]:
        metrics_df, predictions = evaluate_candidates(features, feature_cols, splits_dir, selected_models, task, "extreme_screening")
        summary = summarize_model_metrics(metrics_df)
        summary["tail_fraction_per_side"] = float(task.replace("tail", "")) / 100.0
        summary["coverage"] = summary["test_n"] / summary["test_n"].max() if not summary.empty else math.nan
        all_rows.append(summary)
        all_preds.append(predictions)
    out = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    pred = pd.concat(all_preds, ignore_index=True) if all_preds else pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "extreme_screening_summary.csv", index=False, encoding="utf-8-sig")
    pred.to_csv(out_dir / "extreme_screening_predictions.csv", index=False, encoding="utf-8-sig")
    return out


def run_selective_prediction(
    predictions: pd.DataFrame,
    model_name: str,
    out_dir: Path,
    coverages: list[float] | None = None,
) -> pd.DataFrame:
    if coverages is None:
        coverages = [1.00, 0.80, 0.70, 0.60, 0.50]
    pred = predictions[predictions["model"].eq(model_name) & predictions["task"].eq("median_all")].copy()
    rows: list[dict[str, Any]] = []
    selected_parts: list[pd.DataFrame] = []
    for fold, fold_df in pred.groupby("fold"):
        val = fold_df[fold_df["split"].eq("val")].copy()
        test = fold_df[fold_df["split"].eq("test")].copy()
        if val.empty or test.empty:
            continue
        for coverage in coverages:
            cutoff = -np.inf if coverage >= 1.0 else float(val["confidence"].quantile(1.0 - coverage))
            selected = test[test["confidence"].ge(cutoff)].copy()
            selected["target_coverage"] = coverage
            selected["confidence_threshold"] = cutoff
            selected_parts.append(selected)
            rows.append(
                {
                    "fold": int(fold),
                    "model": model_name,
                    "target_coverage": coverage,
                    "confidence_threshold": cutoff,
                    "coverage": float(len(selected) / len(test)) if len(test) else math.nan,
                    "number_of_predicted_samples": int(len(selected)),
                    "number_of_rejected_samples": int(len(test) - len(selected)),
                    **metric_dict(
                        selected["y_true"].to_numpy(),
                        selected["y_pred"].to_numpy(),
                        selected["y_score"].to_numpy(),
                    ),
                }
            )
    by_fold = pd.DataFrame(rows)
    selected_df = pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    summary_records = []
    for coverage, sub in by_fold.groupby("target_coverage"):
        rec = {
            "target_coverage": float(coverage),
            "confidence_threshold_mean": float(sub["confidence_threshold"].replace(-np.inf, np.nan).mean()),
            "coverage": float(sub["coverage"].mean()),
            "number_of_predicted_samples": float(sub["number_of_predicted_samples"].mean()),
            "number_of_rejected_samples": float(sub["number_of_rejected_samples"].mean()),
        }
        for metric in ["accuracy", "balanced_accuracy", "roc_auc", "macro_f1"]:
            rec[metric] = float(sub[metric].mean())
            rec[f"{metric}_std"] = float(sub[metric].std(ddof=1)) if sub[metric].notna().sum() > 1 else math.nan
        summary_records.append(rec)
    summary = pd.DataFrame(summary_records).sort_values("target_coverage")
    out_dir.mkdir(parents=True, exist_ok=True)
    by_fold.to_csv(out_dir / "selective_prediction_by_fold.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(out_dir / "selective_prediction_selected_samples.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "selective_prediction_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def plot_confusion_matrix(cm: np.ndarray, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Greens")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks([0, 1], ["Low", "High"])
    ax.set_yticks([0, 1], ["Low", "High"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def make_diagnostics(best_predictions: pd.DataFrame, selected_summary: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    test = best_predictions[best_predictions["split"].eq("test")].copy()
    cm = confusion_matrix(test["y_true"], test["y_pred"], labels=[0, 1])
    plot_confusion_matrix(cm, figures_dir / "best_model_confusion_matrix.png", "Best validation-selected model: test confusion matrix")

    split_rows = []
    for split, part in best_predictions.groupby("split"):
        split_rows.append({"split": split, **metric_dict(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy())})
    split_df = pd.DataFrame(split_rows)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.bar(split_df["split"], split_df["roc_auc"], color=["#0B7A53", "#E47B00", "#2D6A9F"])
    ax.set_ylim(0.5, max(0.85, float(split_df["roc_auc"].max()) + 0.04))
    ax.set_ylabel("AUC")
    ax.set_title("Train / validation / test AUC", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(figures_dir / "train_val_test_auc_bar.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for split, color in [("train", "#0B7A53"), ("val", "#E47B00"), ("test", "#2D6A9F")]:
        sub = best_predictions[best_predictions["split"].eq(split)]
        ax.hist(sub["y_score"], bins=24, alpha=0.45, density=True, label=split, color=color)
    ax.set_xlabel("High score")
    ax.set_ylabel("Density")
    ax.set_title("High-score distribution by split", fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "high_score_distribution_train_val_test.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    rng = np.random.default_rng(611)
    x = test["y_true"].to_numpy(dtype=float) + rng.normal(0, 0.035, size=len(test))
    colors = np.where(test["y_pred"].eq(test["y_true"]), "#0B7A53", "#C44E52")
    ax.scatter(x, test["y_score"], s=18, alpha=0.70, c=colors, edgecolors="none")
    ax.set_xticks([0, 1], ["True low", "True high"])
    ax.set_ylabel("Predicted high score")
    ax.set_title("Predicted probability by true label", fontweight="bold")
    ax.grid(axis="y", color="#D8E7DF")
    fig.tight_layout()
    fig.savefig(figures_dir / "predicted_probability_by_true_label.png", dpi=220)
    plt.close(fig)

    if not selected_summary.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        ax.plot(selected_summary["coverage"] * 100, selected_summary["accuracy"], marker="o", color="#0B7A53", label="Accuracy")
        ax.plot(
            selected_summary["coverage"] * 100,
            selected_summary["balanced_accuracy"],
            marker="o",
            color="#2D6A9F",
            label="Balanced accuracy",
        )
        ax.set_xlabel("Selected test coverage (%)")
        ax.set_ylabel("Metric")
        ax.set_ylim(0.55, max(0.85, float(selected_summary[["accuracy", "balanced_accuracy"]].max().max()) + 0.04))
        ax.grid(axis="y", color="#D8E7DF")
        ax.set_title("Selective prediction: coverage vs accuracy", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "selective_prediction_coverage_accuracy.png", dpi=220)
        plt.close(fig)


def plot_feature_importance(model: object, feature_cols: list[str], path: Path) -> None:
    names: list[str] | None = None
    values: np.ndarray | None = None
    try:
        if isinstance(model, Pipeline):
            steps = dict(model.named_steps)
            final = steps.get("model")
            selected_names = np.array(feature_cols, dtype=object)
            if "select" in steps and hasattr(steps["select"], "get_support"):
                selected_names = selected_names[steps["select"].get_support()]
            if hasattr(final, "coef_"):
                values = np.abs(np.asarray(final.coef_).ravel())
                names = list(selected_names[: len(values)])
            elif hasattr(final, "feature_importances_"):
                values = np.asarray(final.feature_importances_)
                names = list(selected_names[: len(values)])
        elif hasattr(model, "feature_importances_"):
            values = np.asarray(model.feature_importances_)
            names = feature_cols
        if values is None or names is None:
            return
        order = np.argsort(values)[::-1][:30]
        fig, ax = plt.subplots(figsize=(8.0, 7.0))
        ax.barh(np.array(names)[order][::-1], values[order][::-1], color="#0B7A53")
        ax.set_title("Top 30 feature importance / coefficient magnitude", fontweight="bold")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        fig.savefig(path, dpi=220)
        plt.close(fig)
    except Exception:
        return


def fit_best_on_fold1(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    estimator: object,
) -> object:
    df = load_fold(features, feature_cols, splits_dir, 1, VIEW, PLANT, TARGET, "all")
    fold_col = "fold_1"
    train_groups = (
        df[df[fold_col].eq("train")][["group_plot_rep_n", TARGET]]
        .drop_duplicates("group_plot_rep_n")
        .reset_index(drop=True)
    )
    low_cut, high_cut, _ = get_cutoffs(train_groups, TARGET, "median_all")
    y_all = label_for_task(df[TARGET].astype(float).to_numpy(), low_cut, high_cut, "median_all")
    train_mask = df[fold_col].eq("train").to_numpy() & (y_all >= 0)
    model = clone(estimator)
    model.fit(df.loc[train_mask, feature_cols], y_all[train_mask])
    return model


def run_group_aggregation(out_dir: Path) -> dict[str, Any]:
    script = SCRIPT_DIR / "group_level_score_aggregation_nute_611.py"
    if not script.exists():
        return {"status": "skipped", "reason": "script missing"}
    cmd = [
        sys.executable,
        str(script),
        "--output-dir",
        str(out_dir),
    ]
    try:
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}
    summary_path = out_dir / "group_aggregation_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        best = summary.sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False]).head(1)
        return {"status": "ok", "summary_path": str(summary_path.relative_to(ROOT)), "best_row": best.to_dict("records")[0] if not best.empty else {}}
    return {"status": "ok", "summary_path": None}


def write_summary(
    out_dir: Path,
    baseline: dict[str, Any],
    skipped: list[str],
    model_summary: pd.DataFrame,
    best: pd.Series,
    feature_summary: pd.DataFrame,
    extreme_summary: pd.DataFrame,
    selective_summary: pd.DataFrame,
    group_result: dict[str, Any],
) -> None:
    model_top = model_summary.head(12).copy()
    feature_top = feature_summary.head(8).copy()
    extreme_top = (
        extreme_summary.sort_values(["test_accuracy", "test_roc_auc"], ascending=[False, False]).head(8)
        if not extreme_summary.empty
        else pd.DataFrame()
    )
    improved_acc = float(best["test_accuracy"]) - float(baseline["test_accuracy"])
    improved_auc = float(best["test_roc_auc"]) - float(baseline["test_auc"])
    if improved_acc >= 0.02 and float(best["train_val_auc_gap"]) <= 0.12:
        recommendation = "Candidate improvement is large enough to justify follow-up repeated-split validation before changing any formal result."
    elif improved_acc > 0:
        recommendation = "Candidate improvement is small and exploratory; keep the current formal 6.11 result unchanged."
    else:
        recommendation = "No validation-selected all-sample improvement over the formal baseline; keep these results as evidence for future optimization only."

    def table(df: pd.DataFrame, cols: list[str]) -> str:
        if df.empty:
            return "_No rows._"
        view = df[[col for col in cols if col in df.columns]].copy()
        header = "| " + " | ".join(view.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(view.columns)) + " |"
        rows = []
        for _, row in view.iterrows():
            cells = []
            for value in row.tolist():
                if isinstance(value, (float, np.floating)):
                    cells.append("" if math.isnan(float(value)) else f"{float(value):.3f}")
                else:
                    cells.append(str(value).replace("\n", " "))
            rows.append("| " + " | ".join(cells) + " |")
        return "\n".join([header, sep, *rows])

    lines = [
        "# NUtE Accuracy Boost Exploratory Experiments (6.11 corrected)",
        "",
        "Status: exploratory / additional experiment. This file does not replace the formal corrected 6.11 reporting results.",
        "",
        "## 1. Baseline Recheck",
        "",
        f"- Test accuracy: `{baseline['test_accuracy']:.3f}`",
        f"- Test balanced accuracy: `{baseline['test_balanced_accuracy']:.3f}`",
        f"- Test AUC: `{baseline['test_auc']:.3f}`",
        f"- Train-val AUC gap: `{baseline['train_val_auc_gap']:.3f}`",
        f"- Leaking group count: `{baseline['leaking_group_count']}`",
        "",
        "The baseline recheck matches the current corrected high/low storyline, so additional exploration continued.",
        "",
        "## 2. Model Search",
        "",
        table(
            model_top,
            [
                "model",
                "val_roc_auc",
                "val_accuracy",
                "val_balanced_accuracy",
                "test_roc_auc",
                "test_accuracy",
                "train_val_auc_gap",
            ],
        ),
        "",
        "Validation-selected best candidate:",
        "",
        f"- Model: `{best['model']}`",
        f"- Validation AUC: `{best['val_roc_auc']:.3f}`",
        f"- Test accuracy: `{best['test_accuracy']:.3f}`",
        f"- Test AUC: `{best['test_roc_auc']:.3f}`",
        f"- Train-val AUC gap: `{best['train_val_auc_gap']:.3f}`",
        f"- Delta vs baseline test accuracy: `{improved_acc:+.3f}`",
        f"- Delta vs baseline test AUC: `{improved_auc:+.3f}`",
        "",
        "Skipped optional packages:",
        "",
    ]
    if skipped:
        lines.extend([f"- {item}" for item in skipped])
    else:
        lines.append("- None.")

    lines.extend(
        [
            "",
            "## 3. Feature Selection / Dimensionality",
            "",
            table(
                feature_top,
                [
                    "model",
                    "val_roc_auc",
                    "val_accuracy",
                    "test_roc_auc",
                    "test_accuracy",
                    "train_val_auc_gap",
                    "top_features",
                ],
            ),
            "",
            "## 4. Extreme High/Low Screening",
            "",
            table(
                extreme_top,
                [
                    "task",
                    "model",
                    "tail_fraction_per_side",
                    "coverage",
                    "val_roc_auc",
                    "test_roc_auc",
                    "test_accuracy",
                    "test_n",
                ],
            ),
            "",
            "Extreme screening changes the task and must be reported with coverage. It should not be mixed with all-sample accuracy.",
            "",
            "## 5. Selective Prediction",
            "",
            table(
                selective_summary,
                [
                    "target_coverage",
                    "coverage",
                    "accuracy",
                    "balanced_accuracy",
                    "roc_auc",
                    "number_of_predicted_samples",
                    "number_of_rejected_samples",
                ],
            ),
            "",
            "## 6. Group Aggregation",
            "",
            f"- Status: `{group_result.get('status')}`",
            f"- Summary path: `{group_result.get('summary_path')}`",
            f"- Best row: `{json.dumps(group_result.get('best_row', {}), ensure_ascii=False)}`",
            "",
            "## 7. Diagnostics",
            "",
            "Key figures are saved in `outputs/accuracy_boost_611/figures/`:",
            "",
            "- `best_model_confusion_matrix.png`",
            "- `train_val_test_auc_bar.png`",
            "- `high_score_distribution_train_val_test.png`",
            "- `predicted_probability_by_true_label.png`",
            "- `selective_prediction_coverage_accuracy.png`",
            "- `feature_importance_top30.png` when the selected model exposes interpretable weights/importances",
            "",
            "## 8. Recommendation",
            "",
            recommendation,
            "",
            "Do not add these exploratory results to the PPT unless they pass repeated split or unseen-variety validation. They are useful for future optimization discussion and GitHub-visible reproducibility.",
        ]
    )
    text = "\n".join(lines)
    (out_dir / "ACCURACY_BOOST_SUMMARY.md").write_text(text, encoding="utf-8")
    (ROOT / "ACCURACY_BOOST_SUMMARY.md").write_text(text, encoding="utf-8")


def summary_only(out_dir: Path) -> None:
    baseline_path = out_dir / "00_baseline_recheck" / "baseline_recheck_summary.json"
    model_summary_path = out_dir / "01_model_search" / "model_search_summary.csv"
    feature_summary_path = out_dir / "02_feature_selection" / "feature_selection_summary.csv"
    extreme_summary_path = out_dir / "03_extreme_screening" / "extreme_screening_summary.csv"
    selective_summary_path = out_dir / "04_selective_prediction" / "selective_prediction_summary.csv"
    group_summary_path = out_dir / "05_group_aggregation" / "group_aggregation_summary.csv"
    skipped_path = out_dir / "01_model_search" / "skipped_optional_models.json"

    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    model_summary = pd.read_csv(model_summary_path)
    feature_summary = pd.read_csv(feature_summary_path)
    extreme_summary = pd.read_csv(extreme_summary_path)
    selective_summary = pd.read_csv(selective_summary_path)
    skipped = json.loads(skipped_path.read_text(encoding="utf-8")) if skipped_path.exists() else []
    best = choose_best(model_summary, "median_all")
    group_result: dict[str, Any] = {"status": "missing", "summary_path": None}
    if group_summary_path.exists():
        group = pd.read_csv(group_summary_path)
        top = group.sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False]).head(1)
        group_result = {
            "status": "ok",
            "summary_path": str(group_summary_path.relative_to(ROOT)),
            "best_row": top.to_dict("records")[0] if not top.empty else {},
        }
    write_summary(out_dir, baseline, skipped, model_summary, best, feature_summary, extreme_summary, selective_summary, group_result)
    run_info_path = out_dir / "run_info.json"
    run_info = json.loads(run_info_path.read_text(encoding="utf-8")) if run_info_path.exists() else {}
    run_info["status"] = "complete"
    run_info["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run_info["best_model"] = str(best["model"])
    run_info["best_val_auc"] = float(best["val_roc_auc"])
    run_info["best_test_accuracy"] = float(best["test_accuracy"])
    run_info["best_test_auc"] = float(best["test_roc_auc"])
    run_info["summary_only_regenerated"] = True
    run_info_path.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    dirs = ensure_dirs(out_dir)
    if args.summary_only:
        summary_only(out_dir)
        print(f"Regenerated accuracy boost summary from existing outputs in {out_dir}")
        return

    run_info: dict[str, Any] = {
        "features_csv": str(Path(args.features_csv).relative_to(ROOT)),
        "splits_dir": str(Path(args.splits_dir).relative_to(ROOT)),
        "baseline_predictions": str(Path(args.baseline_predictions).relative_to(ROOT)),
        "output_dir": str(out_dir.relative_to(ROOT)),
        "seed": args.seed,
        "quick": args.quick,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline = baseline_recheck(Path(args.baseline_predictions), dirs["baseline"], Path(args.splits_dir))
    print("Baseline recheck:", baseline)

    features, feature_cols = read_features(Path(args.features_csv))
    candidates, skipped = model_candidates(args.seed, quick=args.quick)
    metrics_df, predictions = evaluate_candidates(features, feature_cols, Path(args.splits_dir), candidates, "median_all", "full_701")
    model_summary = summarize_model_metrics(metrics_df)
    dirs["model_search"].mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(dirs["model_search"] / "model_search_fold_metrics.csv", index=False, encoding="utf-8-sig")
    model_summary.to_csv(dirs["model_search"] / "model_search_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(dirs["model_search"] / "model_search_predictions.csv", index=False, encoding="utf-8-sig")
    (dirs["model_search"] / "skipped_optional_models.json").write_text(json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8")

    best = choose_best(model_summary, "median_all")
    best_model_name = str(best["model"])
    best_candidates = {best_model_name: candidates[best_model_name]}
    print("Best validation-selected model:", best_model_name)

    feature_summary, feature_predictions = run_feature_selection(
        features, feature_cols, Path(args.splits_dir), dirs["feature_selection"], args.seed, args.quick
    )
    extreme_summary = run_extreme_screening(features, feature_cols, Path(args.splits_dir), best_candidates, dirs["extreme"])
    selective_summary = run_selective_prediction(predictions, best_model_name, dirs["selective"])

    best_predictions = predictions[predictions["model"].eq(best_model_name) & predictions["task"].eq("median_all")].copy()
    make_diagnostics(best_predictions, selective_summary, dirs["figures"])
    try:
        model_for_importance = fit_best_on_fold1(features, feature_cols, Path(args.splits_dir), candidates[best_model_name])
        plot_feature_importance(model_for_importance, feature_cols, dirs["figures"] / "feature_importance_top30.png")
    except Exception as exc:
        (dirs["figures"] / "feature_importance_top30_skipped.txt").write_text(str(exc), encoding="utf-8")

    group_result = {"status": "skipped", "reason": "disabled by --skip-group-aggregation"}
    if not args.skip_group_aggregation:
        group_result = run_group_aggregation(dirs["group"])

    write_summary(out_dir, baseline, skipped, model_summary, best, feature_summary, extreme_summary, selective_summary, group_result)
    run_info["status"] = "complete"
    run_info["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    run_info["best_model"] = best_model_name
    run_info["best_val_auc"] = float(best["val_roc_auc"])
    run_info["best_test_accuracy"] = float(best["test_accuracy"])
    run_info["best_test_auc"] = float(best["test_roc_auc"])
    run_info["skipped_optional_models"] = skipped
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved accuracy boost outputs to {out_dir}")


if __name__ == "__main__":
    main()
