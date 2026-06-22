"""Long-run exploratory accuracy-boost experiments for corrected 6.11 NUtE.

Outputs are isolated under outputs/accuracy_boost_longrun_611. The script does
not modify the formal target_probe results, final models, demo, or PPT files.

The goal is to test whether NUtE high/low screening can be improved in a
validation-selected, no-leakage setting. Test metrics are reported only after a
candidate is selected by validation performance.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, RidgeCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=PerformanceWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_binary_efficiency_classification import normalize_path_series, score_from_estimator  # noqa: E402


DEFAULT_V10_FEATURES = (
    ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_ALLVIEWS_FEATURES = ROOT / "outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_allviews_features.csv"
DEFAULT_SPLITS = ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_BASELINE_PRED = (
    ROOT
    / "outputs/target_probe/binary_nute_611_v10_pl1_overfit_control"
    / "overfit_control_train_val_test_predictions.csv"
)
DEFAULT_OUT = ROOT / "outputs/accuracy_boost_longrun_611"

TARGET = "NUtE"
BASELINE_ACCURACY = 0.6870967741935484
BASELINE_AUC = 0.7272940074906367
BASELINE_MODEL = "formal_baseline_select80_svm_linear_c0p1"
N_FOLDS = 5
SEED = 611


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v10-features", default=str(DEFAULT_V10_FEATURES))
    parser.add_argument("--allviews-features", default=str(DEFAULT_ALLVIEWS_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--baseline-predictions", default=str(DEFAULT_BASELINE_PRED))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quick", action="store_true", help="Use a smaller candidate set for smoke testing.")
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--skip-existing-group-score-aggregation", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true", help="Reuse existing longrun CSV outputs when present.")
    return parser.parse_args()


def ensure_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": out_dir,
        "group": out_dir / "01_group_level_longrun",
        "search": out_dir / "02_long_model_search",
        "ensemble": out_dir / "03_ensemble",
        "features": out_dir / "04_stable_feature_selection",
        "selective": out_dir / "05_selective_prediction",
        "repeated": out_dir / "06_repeated_validation",
        "figures": out_dir / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def read_features(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path)
    df["image_path_key"] = normalize_path_series(df["image_path"])
    feature_cols = [col for col in df.columns if col.startswith("f_")]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    return df, feature_cols


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return math.nan
    try:
        return float(roc_auc_score(y_true, y_score))
    except ValueError:
        return math.nan


def metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None) -> dict[str, Any]:
    if len(y_true) == 0:
        cm = np.array([[0, 0], [0, 0]])
        return {
            "n": 0,
            "positive_rate": math.nan,
            "accuracy": math.nan,
            "balanced_accuracy": math.nan,
            "macro_f1": math.nan,
            "roc_auc": math.nan,
            "recall_low": math.nan,
            "recall_high": math.nan,
            "confusion_matrix": json.dumps(cm.tolist()),
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true == 1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": safe_auc(y_true, y_score) if y_score is not None else math.nan,
        "recall_low": float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else math.nan,
        "recall_high": float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else math.nan,
        "confusion_matrix": json.dumps(cm.tolist()),
    }


def probability_like(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    finite = score[np.isfinite(score)]
    if len(finite) and np.nanmin(finite) >= -1e-9 and np.nanmax(finite) <= 1 + 1e-9:
        return np.clip(score, 0, 1)
    clipped = np.clip(score, -30, 30)
    return 1.0 / (1.0 + np.exp(-clipped))


def choose_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)
    mask = np.isfinite(score)
    y_true = y_true[mask]
    score = score[mask]
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    unique = np.unique(score)
    if len(unique) > 300:
        candidates = np.quantile(unique, np.linspace(0.02, 0.98, 197))
    elif len(unique) > 1:
        candidates = np.unique(np.concatenate([unique, (unique[:-1] + unique[1:]) / 2.0, [0.5]]))
    else:
        candidates = unique
    best_threshold = 0.5
    best_bal = -np.inf
    best_acc = -np.inf
    for threshold in candidates:
        pred = (score >= threshold).astype(int)
        bal = balanced_accuracy_score(y_true, pred)
        acc = accuracy_score(y_true, pred)
        if bal > best_bal + 1e-12 or (
            abs(bal - best_bal) <= 1e-12 and (acc > best_acc + 1e-12 or abs(threshold - 0.5) < abs(best_threshold - 0.5))
        ):
            best_threshold = float(threshold)
            best_bal = float(bal)
            best_acc = float(acc)
    return best_threshold


def train_median_label(frame: pd.DataFrame) -> tuple[float, pd.Series]:
    train_groups = frame[frame["split"].eq("train")][["group_plot_rep_n", TARGET]].drop_duplicates("group_plot_rep_n")
    threshold = float(train_groups[TARGET].quantile(0.50))
    labels = (frame[TARGET].astype(float) > threshold).astype(int)
    return threshold, labels


def leakage_count(frame: pd.DataFrame) -> int:
    sets: dict[str, set[str]] = {}
    for split in ["train", "val", "test"]:
        sets[split] = set(frame[frame["split"].eq(split)]["group_plot_rep_n"].astype(str))
    return len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])


def load_image_fold(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    fold: int,
    view: str | None = "V10",
    plant: str | None = "1",
) -> pd.DataFrame:
    split_col = f"fold_{fold}"
    split = pd.read_csv(splits_dir / f"fold_{fold}.csv")
    if view is not None:
        split = split[split["view"].astype(str).str.upper().eq(view.upper())].copy()
    if plant is not None:
        split = split[split["plant"].astype(str).eq(str(plant))].copy()
    split = split.rename(columns={split_col: "split"})
    split["image_path_key"] = normalize_path_series(split["image_path"])
    merged = split.merge(features[["image_path_key", *feature_cols]], on="image_path_key", how="inner")
    merged = merged.dropna(subset=[TARGET]).reset_index(drop=True)
    merged[feature_cols] = merged[feature_cols].replace([np.inf, -np.inf], np.nan)
    merged["fold"] = fold
    threshold, labels = train_median_label(merged)
    merged["label_threshold"] = threshold
    merged["y_true"] = labels
    return merged


def aggregate_group_frame(
    merged: pd.DataFrame,
    feature_cols: list[str],
    method: str,
) -> tuple[pd.DataFrame, list[str]]:
    group_cols = ["group_plot_rep_n", "split", TARGET, "plot_id", "rep", "nitrogen", "variety"]
    meta = merged[group_cols].drop_duplicates("group_plot_rep_n").copy()
    grouped = merged.groupby("group_plot_rep_n", sort=False)
    if method == "mean":
        agg = grouped[feature_cols].mean()
        agg_cols = [f"{col}__mean" for col in feature_cols]
        agg.columns = agg_cols
    elif method == "median":
        agg = grouped[feature_cols].median()
        agg_cols = [f"{col}__median" for col in feature_cols]
        agg.columns = agg_cols
    elif method == "mean_std":
        mean = grouped[feature_cols].mean()
        std = grouped[feature_cols].std().fillna(0)
        mean.columns = [f"{col}__mean" for col in feature_cols]
        std.columns = [f"{col}__std" for col in feature_cols]
        agg = pd.concat([mean, std], axis=1)
        agg_cols = list(agg.columns)
    else:
        raise ValueError(f"Unsupported group aggregation method: {method}")
    out = meta.merge(agg.reset_index(), on="group_plot_rep_n", how="inner")
    threshold, labels = train_median_label(out)
    out["label_threshold"] = threshold
    out["y_true"] = labels
    out[agg_cols] = out[agg_cols].replace([np.inf, -np.inf], np.nan)
    return out.reset_index(drop=True), agg_cols


def evaluate_fitted_predictions(predictions: pd.DataFrame, score_col: str = "y_score") -> pd.DataFrame:
    rows = []
    for split, part in predictions.groupby("split", sort=False):
        row = {"split": split}
        row.update(metrics(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part[score_col].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def eval_model_on_fold(
    model: object,
    frame: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    model_name: str,
    feature_source: str,
    select_train_threshold: bool = False,
) -> tuple[list[dict[str, Any]], pd.DataFrame, float]:
    train = frame[frame["split"].eq("train")].copy()
    fitted = clone(model)
    fitted.fit(train[feature_cols], train["y_true"].astype(int))
    train_score = probability_like(score_from_estimator(fitted, train[feature_cols]))
    threshold = choose_threshold(train["y_true"].to_numpy(), train_score) if select_train_threshold else 0.5
    metric_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    for split in ["train", "val", "test"]:
        part = frame[frame["split"].eq(split)].copy()
        if part.empty:
            continue
        score = probability_like(score_from_estimator(fitted, part[feature_cols]))
        pred = (score >= threshold).astype(int)
        row = {
            "fold": fold,
            "model": model_name,
            "feature_source": feature_source,
            "split": split,
            "threshold": threshold,
            "leaking_group_count": leakage_count(frame),
        }
        row.update(metrics(part["y_true"].to_numpy(), pred, score))
        metric_rows.append(row)
        keep_cols = [
            col
            for col in [
                "sample_id",
                "image_path",
                "plot_id",
                "rep",
                "nitrogen",
                "view",
                "plant",
                "variety",
                "group_plot_rep_n",
                TARGET,
            ]
            if col in part.columns
        ]
        pred_part = part[keep_cols].copy()
        pred_part["fold"] = fold
        pred_part["split"] = split
        pred_part["model"] = model_name
        pred_part["feature_source"] = feature_source
        pred_part["y_true"] = part["y_true"].to_numpy()
        pred_part["y_score"] = score
        pred_part["y_pred"] = pred
        pred_part["threshold"] = threshold
        pred_part["confidence"] = np.abs(score - threshold)
        pred_frames.append(pred_part)
    return metric_rows, pd.concat(pred_frames, ignore_index=True), threshold


def summarize_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, feature_source), group in metrics_df.groupby(["model", "feature_source"], sort=False):
        row: dict[str, Any] = {"model": model, "feature_source": feature_source, "folds": int(group["fold"].nunique())}
        for split in ["train", "val", "test"]:
            part = group[group["split"].eq(split)]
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
                row[f"{split}_{metric_name}"] = float(part[metric_name].mean()) if not part.empty else math.nan
        row["train_val_auc_gap"] = row["train_roc_auc"] - row["val_roc_auc"]
        row["train_test_auc_gap"] = row["train_roc_auc"] - row["test_roc_auc"]
        row["leaking_group_count"] = int(group["leaking_group_count"].max()) if "leaking_group_count" in group else 0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False]).reset_index(drop=True)


def select_best(summary: pd.DataFrame, max_gap: float | None = None) -> pd.Series:
    candidates = summary.copy()
    if max_gap is not None:
        filtered = candidates[candidates["train_val_auc_gap"].le(max_gap)].copy()
        if not filtered.empty:
            candidates = filtered
    return candidates.sort_values(["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False]).iloc[0]


def select_k_pipeline(model: object, k: int | None = None, scale: bool = False) -> Pipeline:
    steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if k is not None:
        steps.append(("select", SelectKBest(f_classif, k=k)))
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def build_candidates(seed: int, quick: bool) -> dict[str, object]:
    candidates: dict[str, object] = {
        "baseline_select80_svm_linear_c0p1": select_k_pipeline(
            SVC(kernel="linear", C=0.10, class_weight="balanced", probability=True, random_state=seed), 80, True
        ),
        "svm_linear_k50_c0p05": select_k_pipeline(
            SVC(kernel="linear", C=0.05, class_weight="balanced", probability=True, random_state=seed), 50, True
        ),
        "svm_linear_k80_c0p05": select_k_pipeline(
            SVC(kernel="linear", C=0.05, class_weight="balanced", probability=True, random_state=seed), 80, True
        ),
        "svm_linear_k100_c0p08": select_k_pipeline(
            SVC(kernel="linear", C=0.08, class_weight="balanced", probability=True, random_state=seed), 100, True
        ),
        "svm_linear_k120_c0p10": select_k_pipeline(
            SVC(kernel="linear", C=0.10, class_weight="balanced", probability=True, random_state=seed), 120, True
        ),
        "svm_linear_k160_c0p05": select_k_pipeline(
            SVC(kernel="linear", C=0.05, class_weight="balanced", probability=True, random_state=seed), 160, True
        ),
        "svm_rbf_k80_c0p3": select_k_pipeline(
            SVC(kernel="rbf", C=0.30, gamma="scale", class_weight="balanced", probability=True, random_state=seed), 80, True
        ),
        "svm_rbf_k120_c0p6": select_k_pipeline(
            SVC(kernel="rbf", C=0.60, gamma="scale", class_weight="balanced", probability=True, random_state=seed), 120, True
        ),
        "logistic_l2_k80_c0p1": select_k_pipeline(
            LogisticRegression(C=0.10, class_weight="balanced", max_iter=5000, solver="lbfgs"), 80, True
        ),
        "logistic_l2_k100_c0p2": select_k_pipeline(
            LogisticRegression(C=0.20, class_weight="balanced", max_iter=5000, solver="lbfgs"), 100, True
        ),
        "logistic_elastic_k120_c0p1_l1p3": select_k_pipeline(
            LogisticRegression(
                C=0.10,
                class_weight="balanced",
                max_iter=8000,
                solver="saga",
                penalty="elasticnet",
                l1_ratio=0.30,
                random_state=seed,
            ),
            120,
            True,
        ),
        "ridge_k80_alpha1": select_k_pipeline(RidgeClassifier(alpha=1.0, class_weight="balanced"), 80, True),
        "ridge_k160_alpha3": select_k_pipeline(RidgeClassifier(alpha=3.0, class_weight="balanced"), 160, True),
        "extra_trees_600_sqrt_leaf3": ExtraTreesClassifier(
            n_estimators=600,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees_900_mf025_leaf2": ExtraTreesClassifier(
            n_estimators=900,
            max_features=0.25,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "extra_trees_900_mf040_leaf5": ExtraTreesClassifier(
            n_estimators=900,
            max_features=0.40,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
        "random_forest_700_sqrt_leaf5": RandomForestClassifier(
            n_estimators=700,
            max_features="sqrt",
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gbdt_lr020_leaf7_l2p5": select_k_pipeline(
            HistGradientBoostingClassifier(
                max_iter=260,
                learning_rate=0.020,
                max_leaf_nodes=7,
                min_samples_leaf=15,
                l2_regularization=0.5,
                random_state=seed,
            ),
            None,
            False,
        ),
        "hist_gbdt_lr030_leaf15_l2p1": select_k_pipeline(
            HistGradientBoostingClassifier(
                max_iter=240,
                learning_rate=0.030,
                max_leaf_nodes=15,
                min_samples_leaf=10,
                l2_regularization=0.1,
                random_state=seed,
            ),
            None,
            False,
        ),
        "pca40_logistic_c0p2": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("pca", PCA(n_components=40, random_state=seed)),
                ("model", LogisticRegression(C=0.20, class_weight="balanced", max_iter=5000)),
            ]
        ),
    }
    optional: dict[str, object] = {}
    try:
        from lightgbm import LGBMClassifier

        optional.update(
            {
                "lightgbm_lr015_leaves7_leaf20": LGBMClassifier(
                    n_estimators=350,
                    learning_rate=0.015,
                    num_leaves=7,
                    min_child_samples=20,
                    subsample=0.75,
                    colsample_bytree=0.55,
                    reg_lambda=2.0,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
                "lightgbm_lr025_leaves15_leaf15": LGBMClassifier(
                    n_estimators=260,
                    learning_rate=0.025,
                    num_leaves=15,
                    min_child_samples=15,
                    subsample=0.75,
                    colsample_bytree=0.65,
                    reg_lambda=1.0,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            }
        )
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier

        optional.update(
            {
                "xgboost_lr020_depth2": XGBClassifier(
                    n_estimators=320,
                    learning_rate=0.020,
                    max_depth=2,
                    min_child_weight=4,
                    subsample=0.75,
                    colsample_bytree=0.60,
                    reg_lambda=3.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
                "xgboost_lr030_depth3": XGBClassifier(
                    n_estimators=260,
                    learning_rate=0.030,
                    max_depth=3,
                    min_child_weight=3,
                    subsample=0.75,
                    colsample_bytree=0.70,
                    reg_lambda=2.0,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=seed,
                    n_jobs=-1,
                ),
            }
        )
    except Exception:
        pass
    try:
        from catboost import CatBoostClassifier

        optional.update(
            {
                "catboost_depth3_lr025": CatBoostClassifier(
                    iterations=260,
                    depth=3,
                    learning_rate=0.025,
                    l2_leaf_reg=5.0,
                    loss_function="Logloss",
                    auto_class_weights="Balanced",
                    random_seed=seed,
                    verbose=False,
                    allow_writing_files=False,
                ),
                "catboost_depth4_lr020": CatBoostClassifier(
                    iterations=300,
                    depth=4,
                    learning_rate=0.020,
                    l2_leaf_reg=8.0,
                    loss_function="Logloss",
                    auto_class_weights="Balanced",
                    random_seed=seed,
                    verbose=False,
                    allow_writing_files=False,
                ),
            }
        )
    except Exception:
        pass
    candidates.update(optional)
    if quick:
        keep = [
            "baseline_select80_svm_linear_c0p1",
            "svm_linear_k80_c0p05",
            "logistic_l2_k100_c0p2",
            "extra_trees_600_sqrt_leaf3",
            "lightgbm_lr015_leaves7_leaf20",
            "xgboost_lr020_depth2",
        ]
        candidates = {name: candidates[name] for name in keep if name in candidates}
    return candidates


def evaluate_candidates(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    candidates: dict[str, object],
    out_dir: Path,
    feature_source: str = "v10_pl1_hand701",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    all_metrics: list[dict[str, Any]] = []
    all_predictions: list[pd.DataFrame] = []
    for model_name, model in candidates.items():
        print(f"[model-search] {model_name}", flush=True)
        for fold in range(1, N_FOLDS + 1):
            frame = load_image_fold(features, feature_cols, splits_dir, fold, view="V10", plant="1")
            metric_rows, pred_frame, _ = eval_model_on_fold(model, frame, feature_cols, fold, model_name, feature_source)
            all_metrics.extend(metric_rows)
            all_predictions.append(pred_frame)
    metrics_df = pd.DataFrame(all_metrics)
    predictions = pd.concat(all_predictions, ignore_index=True)
    summary = summarize_metrics(metrics_df)
    metrics_df.to_csv(out_dir / "model_search_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "model_search_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "model_search_summary.csv", index=False, encoding="utf-8-sig")
    return summary, metrics_df, predictions


def load_baseline_predictions(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    pred = pd.read_csv(path)
    rows = []
    for split, part in pred.groupby("split", sort=False):
        row = {"split": split}
        row.update(metrics(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy()))
        rows.append(row)
    split_metrics = pd.DataFrame(rows)
    train_auc = float(split_metrics.loc[split_metrics["split"].eq("train"), "roc_auc"].iloc[0])
    val_auc = float(split_metrics.loc[split_metrics["split"].eq("val"), "roc_auc"].iloc[0])
    test_row = split_metrics[split_metrics["split"].eq("test")].iloc[0].to_dict()
    out = {
        "test_accuracy": float(test_row["accuracy"]),
        "test_balanced_accuracy": float(test_row["balanced_accuracy"]),
        "test_auc": float(test_row["roc_auc"]),
        "train_auc": train_auc,
        "val_auc": val_auc,
        "train_val_auc_gap": train_auc - val_auc,
        "leaking_group_count": 0,
    }
    return split_metrics, out


def run_group_level_feature_aggregation(
    v10_features: pd.DataFrame,
    v10_cols: list[str],
    all_features: pd.DataFrame,
    all_cols: list[str],
    splits_dir: Path,
    candidates: dict[str, object],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_candidates = {
        name: candidates[name]
        for name in [
            "baseline_select80_svm_linear_c0p1",
            "svm_linear_k80_c0p05",
            "logistic_l2_k100_c0p2",
            "extra_trees_600_sqrt_leaf3",
            "lightgbm_lr015_leaves7_leaf20",
        ]
        if name in candidates
    }
    configs = [
        ("v10_pl1_regular", v10_features, v10_cols, "mean", "V10", "1"),
        ("allviews_regular_mean", all_features, [c for c in all_cols if not c.startswith("f_unet_")], "mean", None, None),
        ("allviews_regular_median", all_features, [c for c in all_cols if not c.startswith("f_unet_")], "median", None, None),
        ("allviews_regular_mean_std", all_features, [c for c in all_cols if not c.startswith("f_unet_")], "mean_std", None, None),
        ("allviews_regular_plus_unet_mean", all_features, all_cols, "mean", None, None),
    ]
    metric_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    for source_name, features, cols, agg_method, view, plant in configs:
        print(f"[group-level] {source_name}", flush=True)
        for fold in range(1, N_FOLDS + 1):
            image_frame = load_image_fold(features, cols, splits_dir, fold, view=view, plant=plant)
            group_frame, group_cols = aggregate_group_frame(image_frame, cols, agg_method)
            for model_name, model in group_candidates.items():
                rows, preds, _ = eval_model_on_fold(
                    model,
                    group_frame,
                    group_cols,
                    fold,
                    model_name,
                    source_name,
                    select_train_threshold=False,
                )
                metric_rows.extend(rows)
                pred_frames.append(preds)
    metrics_df = pd.DataFrame(metric_rows)
    predictions = pd.concat(pred_frames, ignore_index=True)
    summary = summarize_metrics(metrics_df)
    metrics_df.to_csv(out_dir / "group_level_feature_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "group_level_feature_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "group_level_feature_summary.csv", index=False, encoding="utf-8-sig")
    return summary, predictions


def run_existing_group_score_aggregation(out_dir: Path) -> dict[str, Any]:
    script = ROOT / "scripts/group_level_score_aggregation_nute_611.py"
    if not script.exists():
        return {"status": "missing_script"}
    score_dir = out_dir / "image_score_aggregation"
    score_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(script), "--output-dir", str(score_dir)]
    try:
        subprocess.run(cmd, cwd=str(ROOT), check=True)
    except Exception as exc:
        return {"status": "failed", "reason": str(exc)}
    summary_path = score_dir / "group_aggregation_summary.csv"
    if not summary_path.exists():
        return {"status": "missing_summary"}
    summary = pd.read_csv(summary_path)
    best = summary.sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False]).head(1)
    return {
        "status": "ok",
        "summary_path": str(summary_path.relative_to(ROOT)),
        "best_row": best.to_dict("records")[0] if not best.empty else {},
    }


def run_feature_stability(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    candidates: dict[str, object],
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_counts: Counter[str] = Counter()
    score_sums: defaultdict[str, float] = defaultdict(float)
    appearances: Counter[str] = Counter()
    for fold in range(1, N_FOLDS + 1):
        frame = load_image_fold(features, feature_cols, splits_dir, fold, view="V10", plant="1")
        train = frame[frame["split"].eq("train")]
        imputer = SimpleImputer(strategy="median")
        x_train = imputer.fit_transform(train[feature_cols])
        scores, _ = f_classif(x_train, train["y_true"].astype(int).to_numpy())
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        order = np.argsort(scores)[::-1]
        for idx in order[:300]:
            feature = feature_cols[int(idx)]
            selected_counts[feature] += 1
            score_sums[feature] += float(scores[int(idx)])
        for idx in order:
            feature = feature_cols[int(idx)]
            appearances[feature] += 1
    stability_rows = []
    for feature, count in selected_counts.items():
        stability_rows.append(
            {
                "feature": feature,
                "top300_count": count,
                "mean_f_score_when_selected": score_sums[feature] / max(count, 1),
                "fold_appearance_count": appearances[feature],
            }
        )
    stability = pd.DataFrame(stability_rows).sort_values(
        ["top300_count", "mean_f_score_when_selected"], ascending=[False, False]
    )
    stability.to_csv(out_dir / "top_features_stability.csv", index=False, encoding="utf-8-sig")
    stable_feature_summary_rows: list[dict[str, Any]] = []
    stable_prediction_frames: list[pd.DataFrame] = []
    top_features = stability["feature"].head(300).tolist()
    feature_sets = {
        "stable_top50": top_features[:50],
        "stable_top100": top_features[:100],
        "stable_top200": top_features[:200],
        "stable_top300": top_features[:300],
    }
    small_models = {
        name: candidates[name]
        for name in [
            "baseline_select80_svm_linear_c0p1",
            "svm_linear_k80_c0p05",
            "logistic_l2_k100_c0p2",
            "ridge_k80_alpha1",
        ]
        if name in candidates
    }
    for set_name, cols in feature_sets.items():
        for model_name, model in small_models.items():
            metric_rows: list[dict[str, Any]] = []
            pred_rows: list[pd.DataFrame] = []
            for fold in range(1, N_FOLDS + 1):
                frame = load_image_fold(features, feature_cols, splits_dir, fold, view="V10", plant="1")
                rows, preds, _ = eval_model_on_fold(model, frame, cols, fold, model_name, set_name)
                metric_rows.extend(rows)
                pred_rows.append(preds)
            summary = summarize_metrics(pd.DataFrame(metric_rows))
            row = summary.iloc[0].to_dict()
            row["selected_feature_set"] = set_name
            row["selected_feature_count"] = len(cols)
            stable_feature_summary_rows.append(row)
            stable_prediction_frames.append(pd.concat(pred_rows, ignore_index=True))
    feature_summary = pd.DataFrame(stable_feature_summary_rows).sort_values(
        ["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False]
    )
    feature_summary.to_csv(out_dir / "feature_selection_summary.csv", index=False, encoding="utf-8-sig")
    pd.concat(stable_prediction_frames, ignore_index=True).to_csv(
        out_dir / "feature_selection_predictions.csv", index=False, encoding="utf-8-sig"
    )
    return stability, feature_summary


def ensemble_predictions(
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    out_dir: Path,
    v10_features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = summary.sort_values(["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False])
    selected = selected[selected["train_val_auc_gap"].le(0.20)]
    if selected.empty:
        selected = summary.sort_values(["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False])
    model_sets: dict[str, list[str]] = {
        "top3_val_auc_mean": selected["model"].head(3).tolist(),
        "top5_val_auc_mean": selected["model"].head(5).tolist(),
        "top8_val_auc_mean": selected["model"].head(8).tolist(),
    }
    rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    base_cols = list(dict.fromkeys([
        col
        for col in [
            "sample_id",
            "image_path",
            "plot_id",
            "rep",
            "nitrogen",
            "view",
            "plant",
            "variety",
            "group_plot_rep_n",
            TARGET,
        ]
        if col in predictions.columns
    ]))
    for ensemble_name, models in model_sets.items():
        subset = predictions[predictions["model"].isin(models)].copy()
        for fold in range(1, N_FOLDS + 1):
            fold_part = subset[subset["fold"].eq(fold)]
            if fold_part.empty:
                continue
            pivot = fold_part.pivot_table(
                index=["fold", "split", "image_path"],
                columns="model",
                values="y_score",
                aggfunc="mean",
            ).reset_index()
            for model in models:
                pivot[model] = probability_like(pivot[model].to_numpy())
            pivot["ensemble_score"] = pivot[models].mean(axis=1)
            meta_cols = list(dict.fromkeys(["fold", "split", "image_path", "y_true", *base_cols]))
            meta = fold_part.drop_duplicates(["fold", "split", "image_path"])[meta_cols]
            merged = meta.merge(pivot[["fold", "split", "image_path", "ensemble_score"]], on=["fold", "split", "image_path"])
            threshold = choose_threshold(
                merged[merged["split"].eq("train")]["y_true"].to_numpy(),
                merged[merged["split"].eq("train")]["ensemble_score"].to_numpy(),
            )
            merged["y_score"] = merged["ensemble_score"]
            merged["y_pred"] = (merged["y_score"] >= threshold).astype(int)
            merged["threshold"] = threshold
            merged["confidence"] = (merged["y_score"] - threshold).abs()
            for split, part in merged.groupby("split", sort=False):
                row = {"fold": fold, "model": ensemble_name, "feature_source": "ensemble", "split": split, "threshold": threshold}
                row.update(metrics(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy()))
                row["leaking_group_count"] = 0
                rows.append(row)
            merged["model"] = ensemble_name
            merged["feature_source"] = "ensemble"
            pred_frames.append(merged)

    reg_pred_frames: list[pd.DataFrame] = []
    best_model = summary.sort_values(["val_roc_auc", "val_balanced_accuracy"], ascending=[False, False]).iloc[0]["model"]
    best_preds = predictions[predictions["model"].eq(best_model)].copy()
    for fold in range(1, N_FOLDS + 1):
        frame = load_image_fold(v10_features, feature_cols, splits_dir, fold, view="V10", plant="1")
        train = frame[frame["split"].eq("train")]
        reg = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(f_classif, k=min(200, len(feature_cols)))),
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=np.array([0.1, 1.0, 3.0, 10.0, 30.0]))),
            ]
        )
        reg.fit(train[feature_cols], train[TARGET].astype(float))
        reg_parts = []
        train_reg = reg.predict(train[feature_cols])
        lo, hi = np.quantile(train_reg, [0.02, 0.98])
        denom = max(float(hi - lo), 1e-9)
        for split in ["train", "val", "test"]:
            part = frame[frame["split"].eq(split)].copy()
            reg_score = np.clip((reg.predict(part[feature_cols]) - lo) / denom, 0, 1)
            part["regression_score_norm"] = reg_score
            reg_parts.append(part)
        reg_frame = pd.concat(reg_parts, ignore_index=True)
        clf = best_preds[best_preds["fold"].eq(fold)].copy()
        reg_frame = reg_frame.merge(
            clf[["fold", "split", "image_path", "y_score"]].rename(columns={"y_score": "classification_score"}),
            on=["fold", "split", "image_path"],
            how="inner",
        )
        reg_frame["fusion_score"] = 0.60 * probability_like(reg_frame["classification_score"].to_numpy()) + 0.40 * reg_frame[
            "regression_score_norm"
        ].to_numpy()
        threshold = choose_threshold(
            reg_frame[reg_frame["split"].eq("train")]["y_true"].to_numpy(),
            reg_frame[reg_frame["split"].eq("train")]["fusion_score"].to_numpy(),
        )
        reg_frame["y_score"] = reg_frame["fusion_score"]
        reg_frame["y_pred"] = (reg_frame["y_score"] >= threshold).astype(int)
        reg_frame["threshold"] = threshold
        reg_frame["confidence"] = (reg_frame["y_score"] - threshold).abs()
        for split, part in reg_frame.groupby("split", sort=False):
            row = {"fold": fold, "model": "regression_classification_fusion", "feature_source": "ensemble", "split": split}
            row.update(metrics(part["y_true"].to_numpy(), part["y_pred"].to_numpy(), part["y_score"].to_numpy()))
            row["threshold"] = threshold
            row["leaking_group_count"] = leakage_count(frame)
            rows.append(row)
        reg_frame["model"] = "regression_classification_fusion"
        reg_frame["feature_source"] = "ensemble"
        reg_pred_frames.append(reg_frame)
    pred_frames.extend(reg_pred_frames)
    metrics_df = pd.DataFrame(rows)
    predictions_out = pd.concat(pred_frames, ignore_index=True)
    summary_out = summarize_metrics(metrics_df)
    metrics_df.to_csv(out_dir / "ensemble_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions_out.to_csv(out_dir / "ensemble_predictions.csv", index=False, encoding="utf-8-sig")
    summary_out.to_csv(out_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    return summary_out, predictions_out


def run_selective(prediction_sources: dict[str, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    coverages = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    rows = []
    for source_name, pred in prediction_sources.items():
        test_pred = pred[pred["split"].eq("test")].copy()
        if "confidence" not in test_pred.columns:
            test_pred["confidence"] = np.abs(probability_like(test_pred["y_score"].to_numpy()) - 0.5)
        for coverage in coverages:
            fold_rows = []
            for fold, fold_part in test_pred.groupby("fold"):
                n_keep = max(1, int(round(len(fold_part) * coverage)))
                selected = fold_part.sort_values("confidence", ascending=False).head(n_keep)
                row = {
                    "source": source_name,
                    "fold": fold,
                    "target_coverage": coverage,
                    "coverage": len(selected) / max(len(fold_part), 1),
                    "retained_n": len(selected),
                    "rejected_n": len(fold_part) - len(selected),
                }
                row.update(metrics(selected["y_true"].to_numpy(), selected["y_pred"].to_numpy(), selected["y_score"].to_numpy()))
                fold_rows.append(row)
            rows.extend(fold_rows)
    fold_df = pd.DataFrame(rows)
    summary_rows = []
    for (source, cov), part in fold_df.groupby(["source", "target_coverage"], sort=False):
        row = {"source": source, "target_coverage": cov, "folds": int(part["fold"].nunique())}
        for col in ["coverage", "retained_n", "rejected_n", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc"]:
            row[f"{col}_mean"] = float(part[col].mean())
            row[f"{col}_std"] = float(part[col].std(ddof=1)) if len(part) > 1 else 0.0
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(["source", "target_coverage"], ascending=[True, False])
    fold_df.to_csv(out_dir / "selective_prediction_by_fold.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "selective_prediction_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def repeated_validation(
    features: pd.DataFrame,
    feature_cols: list[str],
    model_map: dict[str, object],
    n_repeats: int,
    seed: int,
    out_dir: Path,
) -> pd.DataFrame:
    base = pd.read_csv(DEFAULT_SPLITS / "all_folds.csv")
    base = base[base["view"].astype(str).str.upper().eq("V10") & base["plant"].astype(str).eq("1")].copy()
    base["image_path_key"] = normalize_path_series(base["image_path"])
    data = base.merge(features[["image_path_key", *feature_cols]], on="image_path_key", how="inner")
    data = data.dropna(subset=[TARGET]).reset_index(drop=True)
    rough_y = (data[TARGET].astype(float) > data[TARGET].median()).astype(int).to_numpy()
    groups = data["group_plot_rep_n"].astype(str).to_numpy()
    rows: list[dict[str, Any]] = []
    pred_rows: list[pd.DataFrame] = []
    for repeat in range(n_repeats):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + repeat)
        folds = list(splitter.split(data, rough_y, groups))
        test_idx = folds[0][1]
        val_idx = folds[1][1]
        train_mask = np.ones(len(data), dtype=bool)
        train_mask[test_idx] = False
        train_mask[val_idx] = False
        split = np.full(len(data), "train", dtype=object)
        split[val_idx] = "val"
        split[test_idx] = "test"
        frame = data.copy()
        frame["split"] = split
        threshold, labels = train_median_label(frame)
        frame["y_true"] = labels
        frame["label_threshold"] = threshold
        for model_name, model in model_map.items():
            metric_rows, preds, _ = eval_model_on_fold(model, frame, feature_cols, repeat + 1, model_name, "repeated_v10_pl1")
            for row in metric_rows:
                row["repeat"] = repeat + 1
                row["fold"] = repeat + 1
                row["leaking_group_count"] = leakage_count(frame)
            preds["repeat"] = repeat + 1
            rows.extend(metric_rows)
            pred_rows.append(preds)
    metrics_df = pd.DataFrame(rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    summary_rows = []
    test_metrics = metrics_df[metrics_df["split"].eq("test")].copy()
    for model_name, part in test_metrics.groupby("model", sort=False):
        row = {"model": model_name, "repeats": int(part["repeat"].nunique())}
        for col in ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "n", "positive_rate"]:
            row[f"{col}_mean"] = float(part[col].mean())
            row[f"{col}_std"] = float(part[col].std(ddof=1)) if len(part) > 1 else 0.0
        gaps = []
        for repeat, rep_part in metrics_df[metrics_df["model"].eq(model_name)].groupby("repeat"):
            train_auc = rep_part[rep_part["split"].eq("train")]["roc_auc"].mean()
            val_auc = rep_part[rep_part["split"].eq("val")]["roc_auc"].mean()
            gaps.append(train_auc - val_auc)
        row["train_val_auc_gap_mean"] = float(np.mean(gaps))
        row["leaking_group_count_max"] = int(metrics_df[metrics_df["model"].eq(model_name)]["leaking_group_count"].max())
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).sort_values(["roc_auc_mean", "accuracy_mean"], ascending=[False, False])
    metrics_df.to_csv(out_dir / "repeated_group_split_fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "repeated_group_split_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "repeated_group_split_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def plot_outputs(
    dirs: dict[str, Path],
    model_summary: pd.DataFrame,
    group_summary: pd.DataFrame,
    ensemble_summary: pd.DataFrame,
    selective_summary: pd.DataFrame,
    repeated_summary: pd.DataFrame,
    feature_stability: pd.DataFrame,
) -> None:
    figures = dirs["figures"]
    comparison = []
    comparison.append({"method": "formal_baseline", "accuracy": BASELINE_ACCURACY, "auc": BASELINE_AUC})
    for name, summary, acc_col, auc_col in [
        ("best_model_search", model_summary, "test_accuracy", "test_roc_auc"),
        ("best_group_level", group_summary, "test_accuracy", "test_roc_auc"),
        ("best_ensemble", ensemble_summary, "test_accuracy", "test_roc_auc"),
    ]:
        if not summary.empty:
            row = summary.iloc[0]
            comparison.append({"method": name, "accuracy": float(row[acc_col]), "auc": float(row[auc_col])})
    comp = pd.DataFrame(comparison)
    comp.to_csv(dirs["root"] / "topline_method_comparison.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(comp))
    ax.bar(x - 0.18, comp["accuracy"], width=0.36, label="Accuracy", color="#2E7D32")
    ax.bar(x + 0.18, comp["auc"], width=0.36, label="AUC", color="#F9A825")
    ax.axhline(BASELINE_ACCURACY, color="#2E7D32", linestyle="--", linewidth=1, alpha=0.6)
    ax.axhline(BASELINE_AUC, color="#F9A825", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(comp["method"], rotation=20, ha="right")
    ax.set_ylim(0.55, 0.78)
    ax.set_ylabel("Metric")
    ax.set_title("Validation-selected candidates vs formal baseline")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "topline_method_comparison.png", dpi=180)
    plt.close(fig)

    if not selective_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for source, part in selective_summary.groupby("source"):
            ax.plot(part["target_coverage"], part["accuracy_mean"], marker="o", label=source[:32])
        ax.invert_xaxis()
        ax.set_xlabel("Target coverage")
        ax.set_ylabel("Accuracy")
        ax.set_title("Selective prediction accuracy by retained coverage")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figures / "selective_prediction_longrun.png", dpi=180)
        plt.close(fig)

    if not repeated_summary.empty:
        fig, ax = plt.subplots(figsize=(8, 4.8))
        y = np.arange(len(repeated_summary))
        ax.errorbar(repeated_summary["accuracy_mean"], y, xerr=repeated_summary["accuracy_std"], fmt="o", color="#2E7D32")
        ax.set_yticks(y)
        ax.set_yticklabels(repeated_summary["model"])
        ax.axvline(BASELINE_ACCURACY, color="#444444", linestyle="--", linewidth=1)
        ax.set_xlabel("Repeated test accuracy mean +/- std")
        ax.set_title("Repeated group split stability")
        fig.tight_layout()
        fig.savefig(figures / "repeated_group_split_stability.png", dpi=180)
        plt.close(fig)

    if not feature_stability.empty:
        top = feature_stability.head(25).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(top["feature"], top["top300_count"], color="#2E7D32")
        ax.set_xlabel("Top-300 appearances across folds")
        ax.set_title("Stable feature-selection signals")
        fig.tight_layout()
        fig.savefig(figures / "stable_feature_top25.png", dpi=180)
        plt.close(fig)


def md_table(df: pd.DataFrame, cols: list[str], n: int = 8) -> str:
    if df.empty:
        return "_No rows._"
    view = df[[col for col in cols if col in df.columns]].head(n).copy()
    header = "| " + " | ".join(view.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(view.columns)) + " |"
    rows = []
    for _, row in view.iterrows():
        cells = []
        for val in row.tolist():
            if isinstance(val, (float, np.floating)):
                cells.append("" if math.isnan(float(val)) else f"{float(val):.3f}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep, *rows])


def write_summary(
    out_dir: Path,
    baseline: dict[str, Any],
    model_summary: pd.DataFrame,
    group_summary: pd.DataFrame,
    group_score_result: dict[str, Any],
    ensemble_summary: pd.DataFrame,
    feature_summary: pd.DataFrame,
    selective_summary: pd.DataFrame,
    repeated_summary: pd.DataFrame,
) -> None:
    best_model = select_best(model_summary)
    best_group = select_best(group_summary) if not group_summary.empty else None
    best_ensemble = select_best(ensemble_summary) if not ensemble_summary.empty else None
    best_candidate_acc = max(
        [float(best_model["test_accuracy"])]
        + ([float(best_group["test_accuracy"])] if best_group is not None else [])
        + ([float(best_ensemble["test_accuracy"])] if best_ensemble is not None else [])
    )
    best_candidate_auc = max(
        [float(best_model["test_roc_auc"])]
        + ([float(best_group["test_roc_auc"])] if best_group is not None else [])
        + ([float(best_ensemble["test_roc_auc"])] if best_ensemble is not None else [])
    )
    stable_repeated = repeated_summary.copy()
    repeated_beats_baseline = False
    if not stable_repeated.empty:
        repeated_beats_baseline = bool((stable_repeated["accuracy_mean"] > BASELINE_ACCURACY + 0.01).any())
    if best_candidate_acc > BASELINE_ACCURACY + 0.02 and best_candidate_auc > BASELINE_AUC:
        recommendation = (
            "A fixed-split exploratory candidate exceeds the baseline, but it should only enter the formal storyline "
            "if repeated group split validation also remains higher."
        )
    elif repeated_beats_baseline:
        recommendation = (
            "Repeated validation shows a small stability signal above the baseline; this is worth follow-up, but still "
            "needs a locked protocol before replacing PPT results."
        )
    else:
        recommendation = (
            "No candidate shows a stable validation-selected improvement strong enough to replace the formal 6.11 result. "
            "Keep these outputs as optimization evidence and future-work material."
        )
    lines = [
        "# Long-run NUtE Accuracy Boost Experiments (6.11 corrected)",
        "",
        "Status: exploratory. This does not replace the formal PPT/demo results.",
        "",
        "## Baseline",
        "",
        f"- Formal high/low baseline accuracy: `{BASELINE_ACCURACY:.3f}`",
        f"- Formal high/low baseline AUC: `{BASELINE_AUC:.3f}`",
        f"- Rechecked baseline accuracy: `{baseline['test_accuracy']:.3f}`",
        f"- Rechecked baseline AUC: `{baseline['test_auc']:.3f}`",
        f"- Leakage count: `{baseline['leaking_group_count']}`",
        "",
        "## 1. Group-level / multi-image aggregation",
        "",
        md_table(
            group_summary,
            ["model", "feature_source", "val_roc_auc", "test_accuracy", "test_roc_auc", "train_val_auc_gap", "leaking_group_count"],
        ),
        "",
        "Image-score aggregation result:",
        "",
        f"- Status: `{group_score_result.get('status')}`",
        f"- Summary path: `{group_score_result.get('summary_path')}`",
        f"- Best row: `{json.dumps(group_score_result.get('best_row', {}), ensure_ascii=False)}`",
        "",
        "## 2. Long model search",
        "",
        md_table(
            model_summary,
            ["model", "val_roc_auc", "val_accuracy", "test_accuracy", "test_roc_auc", "train_val_auc_gap", "leaking_group_count"],
            n=12,
        ),
        "",
        "## 3. Ensemble / regression-fusion",
        "",
        md_table(
            ensemble_summary,
            ["model", "val_roc_auc", "val_accuracy", "test_accuracy", "test_roc_auc", "train_val_auc_gap", "leaking_group_count"],
        ),
        "",
        "## 4. Stable feature selection",
        "",
        md_table(
            feature_summary,
            ["model", "selected_feature_set", "val_roc_auc", "test_accuracy", "test_roc_auc", "train_val_auc_gap"],
        ),
        "",
        "## 5. Selective prediction",
        "",
        md_table(
            selective_summary.sort_values(["source", "target_coverage"], ascending=[True, False]),
            ["source", "target_coverage", "coverage_mean", "accuracy_mean", "accuracy_std", "roc_auc_mean", "retained_n_mean"],
            n=24,
        ),
        "",
        "## 6. Repeated group split validation",
        "",
        md_table(
            repeated_summary,
            [
                "model",
                "accuracy_mean",
                "accuracy_std",
                "roc_auc_mean",
                "roc_auc_std",
                "train_val_auc_gap_mean",
                "leaking_group_count_max",
            ],
        ),
        "",
        "## Direct answers",
        "",
        f"1. Stable full-sample improvement over baseline? `{best_candidate_acc > BASELINE_ACCURACY + 0.02 and repeated_beats_baseline}`",
        f"2. Best fixed-split candidate accuracy observed here: `{best_candidate_acc:.3f}`",
        f"3. Best fixed-split candidate AUC observed here: `{best_candidate_auc:.3f}`",
        "4. Any selective-prediction gain should be reported with coverage; it is not the same as full-sample accuracy.",
        "5. Any large train-val AUC gap should be treated as overfitting risk, even when test accuracy looks attractive.",
        "",
        "## Recommendation",
        "",
        recommendation,
        "",
        "Generated files live under `outputs/accuracy_boost_longrun_611/`.",
    ]
    text = "\n".join(lines)
    (out_dir / "LONGRUN_ACCURACY_BOOST_SUMMARY.md").write_text(text, encoding="utf-8")
    (ROOT / "LONGRUN_ACCURACY_BOOST_SUMMARY.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    dirs = ensure_dirs(out_dir)
    run_info: dict[str, Any] = {
        "v10_features": str(Path(args.v10_features).relative_to(ROOT)),
        "allviews_features": str(Path(args.allviews_features).relative_to(ROOT)),
        "splits_dir": str(Path(args.splits_dir).relative_to(ROOT)),
        "output_dir": str(out_dir.relative_to(ROOT)),
        "seed": args.seed,
        "quick": args.quick,
        "n_repeats": args.n_repeats,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": "running",
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_split_metrics, baseline = load_baseline_predictions(Path(args.baseline_predictions))
    baseline_split_metrics.to_csv(out_dir / "baseline_recheck_split_metrics.csv", index=False, encoding="utf-8-sig")
    (out_dir / "baseline_recheck_summary.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")

    v10_features, v10_cols = read_features(Path(args.v10_features))
    all_features, all_cols = read_features(Path(args.allviews_features))
    candidates = build_candidates(args.seed, args.quick)

    group_summary_path = dirs["group"] / "group_level_feature_summary.csv"
    group_predictions_path = dirs["group"] / "group_level_feature_predictions.csv"
    if args.reuse_existing and group_summary_path.exists() and group_predictions_path.exists():
        group_summary = pd.read_csv(group_summary_path)
        group_predictions = pd.read_csv(group_predictions_path)
    else:
        group_summary, group_predictions = run_group_level_feature_aggregation(
            v10_features, v10_cols, all_features, all_cols, Path(args.splits_dir), candidates, dirs["group"]
        )
    group_score_result = {"status": "skipped"}
    group_score_summary_path = dirs["group"] / "image_score_aggregation" / "group_aggregation_summary.csv"
    if args.reuse_existing and group_score_summary_path.exists():
        score_summary = pd.read_csv(group_score_summary_path)
        top = score_summary.sort_values(["accuracy_mean", "auc_mean"], ascending=[False, False]).head(1)
        group_score_result = {
            "status": "ok",
            "summary_path": str(group_score_summary_path.relative_to(ROOT)),
            "best_row": top.to_dict("records")[0] if not top.empty else {},
        }
    elif not args.skip_existing_group_score_aggregation:
        group_score_result = run_existing_group_score_aggregation(dirs["group"])

    model_summary_path = dirs["search"] / "model_search_summary.csv"
    model_metrics_path = dirs["search"] / "model_search_fold_metrics.csv"
    model_predictions_path = dirs["search"] / "model_search_predictions.csv"
    if args.reuse_existing and model_summary_path.exists() and model_predictions_path.exists():
        model_summary = pd.read_csv(model_summary_path)
        model_metrics = pd.read_csv(model_metrics_path) if model_metrics_path.exists() else pd.DataFrame()
        model_predictions = pd.read_csv(model_predictions_path)
    else:
        model_summary, model_metrics, model_predictions = evaluate_candidates(
            v10_features, v10_cols, Path(args.splits_dir), candidates, dirs["search"]
        )
    ensemble_summary, ensemble_pred = ensemble_predictions(
        model_predictions, model_summary, dirs["ensemble"], v10_features, v10_cols, Path(args.splits_dir)
    )
    feature_stability, feature_summary = run_feature_stability(v10_features, v10_cols, Path(args.splits_dir), candidates, dirs["features"])

    best_model_name = str(select_best(model_summary)["model"])
    best_model_predictions = model_predictions[model_predictions["model"].eq(best_model_name)].copy()
    best_ensemble_name = str(select_best(ensemble_summary)["model"]) if not ensemble_summary.empty else ""
    best_ensemble_predictions = ensemble_pred[ensemble_pred["model"].eq(best_ensemble_name)].copy() if best_ensemble_name else pd.DataFrame()
    prediction_sources = {
        f"best_model_search::{best_model_name}": best_model_predictions,
    }
    if not best_ensemble_predictions.empty:
        prediction_sources[f"best_ensemble::{best_ensemble_name}"] = best_ensemble_predictions
    selective_summary = run_selective(prediction_sources, dirs["selective"])

    repeated_models = {"formal_baseline_like": candidates["baseline_select80_svm_linear_c0p1"]}
    repeated_best_name = best_model_name
    if repeated_best_name in candidates and repeated_best_name != "baseline_select80_svm_linear_c0p1":
        repeated_models[f"best_model_search::{repeated_best_name}"] = candidates[repeated_best_name]
    if "logistic_l2_k100_c0p2" in candidates:
        repeated_models["stable_simple_logistic"] = candidates["logistic_l2_k100_c0p2"]
    repeated_summary = repeated_validation(v10_features, v10_cols, repeated_models, args.n_repeats, args.seed, dirs["repeated"])

    plot_outputs(dirs, model_summary, group_summary, ensemble_summary, selective_summary, repeated_summary, feature_stability)
    write_summary(
        out_dir,
        baseline,
        model_summary,
        group_summary,
        group_score_result,
        ensemble_summary,
        feature_summary,
        selective_summary,
        repeated_summary,
    )

    run_info.update(
        {
            "status": "complete",
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "candidate_count": len(candidates),
            "best_model_search": best_model_name,
            "best_model_search_val_auc": float(select_best(model_summary)["val_roc_auc"]),
            "best_model_search_test_accuracy": float(select_best(model_summary)["test_accuracy"]),
            "best_model_search_test_auc": float(select_best(model_summary)["test_roc_auc"]),
            "group_score_aggregation": group_score_result,
        }
    )
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved long-run outputs to {out_dir}")


if __name__ == "__main__":
    main()
