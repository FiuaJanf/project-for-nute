"""Train a first machine-learning baseline for corn nitrogen prediction."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


from .features import extract_features_for_metadata
from .metadata import build_metadata


FEATURE_GROUPS = {
    "color": ("f_rgb_", "f_hsv_", "f_lab_", "f_color_"),
    "vegetation": ("f_index_",),
    "shape": (
        "f_area_",
        "f_bbox_",
        "f_extent",
        "f_perimeter",
        "f_circularity",
        "f_solidity",
        "f_contour_count",
    ),
    "texture": ("f_gray_", "f_laplacian_", "f_sobel_", "f_glcm_", "f_lbp_", "f_gabor_", "f_edge_"),
    "spatial": ("f_seg", "f_grad_"),
}

FEATURE_SETS = {
    "all": ("color", "vegetation", "shape", "texture", "spatial"),
    "color": ("color",),
    "vegetation": ("vegetation",),
    "shape": ("shape",),
    "texture": ("texture",),
    "color_vegetation": ("color", "vegetation"),
    "color_shape": ("color", "shape"),
    "color_texture": ("color", "texture"),
    "color_vegetation_shape": ("color", "vegetation", "shape"),
    "color_vegetation_texture": ("color", "vegetation", "texture"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image", help="Directory containing images and xlsx labels.")
    parser.add_argument("--phenotype-file", default=None, help="Optional phenotype xlsx file.")
    parser.add_argument("--target", default=None, help="Target column. Auto-detected when omitted.")
    parser.add_argument("--output-dir", default="outputs/baseline", help="Where outputs are written.")
    parser.add_argument("--metadata-csv", default=None, help="Optional cached metadata CSV path.")
    parser.add_argument("--features-csv", default=None, help="Optional cached features CSV path.")
    parser.add_argument("--view", default="all", help="Filter view: all, R1, R3, V5, V10.")
    parser.add_argument("--plant", default="all", help="Filter plant: all, 1, 2.")
    parser.add_argument("--limit", type=int, default=0, help="Use only first N samples for a quick test.")
    parser.add_argument("--force-features", action="store_true", help="Recompute feature CSV.")
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SETS),
        default="all",
        help="Feature subset for ablation experiments.",
    )
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="group_plot_rep_n", help="Group column for group split.")
    parser.add_argument("--split-csv", default=None, help="CSV with a fold column containing train/val/test.")
    parser.add_argument("--fold-id", default="fold_1", help="Fold column to use from --split-csv.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Skip slower SVR and use fewer trees.")
    parser.add_argument(
        "--feature-selection",
        choices=["none", "mi", "rf_importance"],
        default="none",
        help="Optional fold-local feature selection fitted on the training split only.",
    )
    parser.add_argument(
        "--mi-threshold",
        type=float,
        default=0.01,
        help="Keep features with mutual information above this threshold when using --feature-selection mi.",
    )
    parser.add_argument(
        "--mi-min-features",
        type=int,
        default=20,
        help="Fallback minimum feature count for MI selection if the threshold keeps too few features.",
    )
    parser.add_argument(
        "--rf-selection-threshold",
        default="median",
        help="SelectFromModel threshold for --feature-selection rf_importance.",
    )
    parser.add_argument(
        "--include-stacking",
        action="store_true",
        help="Add an experimental sklearn StackingRegressor candidate. Off by default because it is slower.",
    )
    parser.add_argument(
        "--include-calibration",
        action="store_true",
        help="Add validation-calibrated variants of each model using a linear y=a*pred+b correction.",
    )
    return parser


def select_feature_columns(feature_cols: list[str], feature_set: str) -> list[str]:
    """Select feature columns for a named ablation experiment."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}. Choose from {sorted(FEATURE_SETS)}")
    selected_groups = FEATURE_SETS[feature_set]
    prefixes: tuple[str, ...] = tuple(
        prefix for group in selected_groups for prefix in FEATURE_GROUPS[group]
    )
    selected = [col for col in feature_cols if col.startswith(prefixes)]
    if not selected:
        raise ValueError(f"No feature columns selected for feature_set={feature_set!r}")
    return selected


def _load_or_build_metadata(args: argparse.Namespace, output_dir: Path) -> tuple[pd.DataFrame, str]:
    if args.metadata_csv and Path(args.metadata_csv).exists():
        metadata = pd.read_csv(args.metadata_csv)
        target_col = args.target or "target"
        return metadata, target_col

    metadata, target_col = build_metadata(args.image_root, args.phenotype_file, args.target)
    metadata_path = Path(args.metadata_csv) if args.metadata_csv else output_dir / "metadata.csv"
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(metadata_path, index=False, encoding="utf-8-sig")
    return metadata, target_col


def _filter_metadata(
    metadata: pd.DataFrame,
    view: str,
    plant: str,
    limit: int,
    seed: int,
) -> pd.DataFrame:
    df = metadata.copy()
    if view.lower() != "all":
        df = df[df["view"].astype(str).str.upper() == view.upper()]
    if plant.lower() != "all":
        df = df[df["plant"].astype(str) == str(plant)]
    if limit and limit > 0:
        df = df.sample(n=min(limit, len(df)), random_state=seed)
    return df.reset_index(drop=True)


def _train_test_indices(
    df: pd.DataFrame,
    split: str,
    group_col: str,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(df))
    if split == "random":
        stratify = df["nitrogen"] if "nitrogen" in df.columns else None
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
        return np.array(train_idx), np.array(test_idx)

    if group_col not in df.columns:
        raise ValueError(f"Group column {group_col!r} not found in metadata.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))
    return train_idx, test_idx


def _indices_from_split_file(
    df: pd.DataFrame,
    split_csv: str | Path,
    fold_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_df = pd.read_csv(split_csv)
    required = {"image_path", fold_id}
    missing = required.difference(split_df.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")

    split_map = split_df[["image_path", fold_id]].copy()
    split_map["image_path"] = split_map["image_path"].astype(str).str.replace("\\", "/", regex=False)
    split_map = split_map.rename(columns={fold_id: "_split"})
    merged = df.copy()
    merged["image_path"] = merged["image_path"].astype(str).str.replace("\\", "/", regex=False)
    merged = merged.merge(split_map, on="image_path", how="left", validate="one_to_one")
    if merged["_split"].isna().any():
        missing_count = int(merged["_split"].isna().sum())
        raise ValueError(f"{missing_count} rows are missing split labels from {split_csv}")

    split_values = set(merged["_split"].astype(str))
    expected = {"train", "val", "test"}
    if not split_values.issubset(expected):
        raise ValueError(f"Unexpected split labels: {sorted(split_values.difference(expected))}")

    train_idx = merged.index[merged["_split"] == "train"].to_numpy()
    val_idx = merged.index[merged["_split"] == "val"].to_numpy()
    test_idx = merged.index[merged["_split"] == "test"].to_numpy()
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError(
            f"Split {fold_id} must contain non-empty train/val/test. "
            f"Got train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )
    return train_idx, val_idx, test_idx


def _selection_k(n_features: int | None, requested: int) -> int:
    if n_features is None:
        return requested
    return max(1, min(int(n_features), requested))


def _make_models(
    seed: int,
    fast: bool,
    n_features: int | None = None,
    include_stacking: bool = False,
) -> dict[str, object]:
    tree_count = 120 if fast else 300
    gradient_count = 120 if fast else 240
    hist_count = 120 if fast else 240
    select_40 = _selection_k(n_features, 40)
    select_80 = _selection_k(n_features, 80)
    models: dict[str, object] = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0, random_state=seed)),
            ]
        ),
        "select40_bayesian_ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_regression, k=select_40)),
                ("model", BayesianRidge()),
            ]
        ),
        "select80_bayesian_ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("select", SelectKBest(score_func=f_regression, k=select_80)),
                ("model", BayesianRidge()),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=gradient_count,
                        learning_rate=0.035,
                        max_depth=2,
                        min_samples_leaf=4,
                        subsample=0.85,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=hist_count,
                        learning_rate=0.035,
                        l2_regularization=0.1,
                        max_leaf_nodes=15,
                        min_samples_leaf=8,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "tree_vote": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    VotingRegressor(
                        estimators=[
                            (
                                "rf",
                                RandomForestRegressor(
                                    n_estimators=tree_count,
                                    random_state=seed,
                                    n_jobs=1,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                ),
                            ),
                            (
                                "et",
                                ExtraTreesRegressor(
                                    n_estimators=tree_count,
                                    random_state=seed,
                                    n_jobs=1,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                ),
                            ),
                            (
                                "gb",
                                GradientBoostingRegressor(
                                    n_estimators=gradient_count,
                                    learning_rate=0.035,
                                    max_depth=2,
                                    min_samples_leaf=4,
                                    subsample=0.85,
                                    random_state=seed,
                                ),
                            ),
                            (
                                "hgb",
                                HistGradientBoostingRegressor(
                                    max_iter=hist_count,
                                    learning_rate=0.035,
                                    l2_regularization=0.1,
                                    max_leaf_nodes=15,
                                    min_samples_leaf=8,
                                    random_state=seed,
                                ),
                            ),
                        ],
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }
    models["hybrid_vote"] = VotingRegressor(
        estimators=[
            ("tree_vote", models["tree_vote"]),
            ("select80_bayesian_ridge", models["select80_bayesian_ridge"]),
        ],
        weights=[1.0, 1.0],
        n_jobs=1,
    )
    if include_stacking:
        stack_tree_count = 80 if fast else 180
        models["stacking_ridge"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    StackingRegressor(
                        estimators=[
                            (
                                "rf",
                                RandomForestRegressor(
                                    n_estimators=stack_tree_count,
                                    random_state=seed,
                                    n_jobs=1,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                ),
                            ),
                            (
                                "et",
                                ExtraTreesRegressor(
                                    n_estimators=stack_tree_count,
                                    random_state=seed,
                                    n_jobs=1,
                                    max_features="sqrt",
                                    min_samples_leaf=2,
                                ),
                            ),
                            (
                                "gb",
                                GradientBoostingRegressor(
                                    n_estimators=max(80, gradient_count // 2),
                                    learning_rate=0.035,
                                    max_depth=2,
                                    min_samples_leaf=4,
                                    subsample=0.85,
                                    random_state=seed,
                                ),
                            ),
                            ("bayesian", BayesianRidge()),
                            ("ridge", RidgeCV(alphas=np.logspace(-3, 3, 20))),
                        ],
                        final_estimator=RidgeCV(alphas=np.logspace(-3, 3, 20)),
                        cv=5,
                        n_jobs=1,
                    ),
                ),
            ]
        )
    if not fast:
        models["svr_rbf"] = TransformedTargetRegressor(
            regressor=Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", SVR(C=10.0, epsilon=0.05, gamma="scale")),
                ]
            ),
            transformer=StandardScaler(),
        )
    return models


def _predict_1d(model: object, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float).ravel()


class LinearCalibratedRegressor:
    """Apply a validation-fitted linear correction to a trained regressor."""

    def __init__(self, base_model: object, slope: float, intercept: float) -> None:
        self.base_model = base_model
        self.slope = float(slope)
        self.intercept = float(intercept)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base_pred = _predict_1d(self.base_model, X)
        return self.slope * base_pred + self.intercept


class MeanEnsembleRegressor:
    """Average predictions from several already-fitted regressors."""

    def __init__(self, models: list[object]) -> None:
        if not models:
            raise ValueError("MeanEnsembleRegressor requires at least one model.")
        self.models = models

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = [_predict_1d(model, X) for model in self.models]
        return np.mean(np.vstack(predictions), axis=0)


class WeightedEnsembleRegressor:
    """Weighted average predictions from several already-fitted regressors."""

    def __init__(self, models: list[object], weights: list[float] | np.ndarray) -> None:
        if not models:
            raise ValueError("WeightedEnsembleRegressor requires at least one model.")
        weights_array = np.asarray(weights, dtype=float).ravel()
        if len(models) != len(weights_array):
            raise ValueError("Number of models and weights must match.")
        if not np.all(np.isfinite(weights_array)):
            raise ValueError("Weights must be finite.")
        if np.any(weights_array < 0):
            raise ValueError("Weights must be non-negative.")
        weight_sum = float(weights_array.sum())
        if weight_sum <= 0:
            raise ValueError("At least one weight must be positive.")
        self.models = models
        self.weights = weights_array / weight_sum

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = [_predict_1d(model, X) for model in self.models]
        return np.average(np.vstack(predictions), axis=0, weights=self.weights)


def _fit_linear_calibrator(
    base_model: object,
    pred_val: np.ndarray,
    y_val: np.ndarray,
) -> LinearCalibratedRegressor | None:
    """Fit a one-dimensional linear calibration model on validation predictions."""
    if len(pred_val) < 8 or float(np.std(pred_val)) < 1e-8:
        return None
    slope, intercept = np.polyfit(pred_val.astype(float), y_val.astype(float), deg=1)
    if not np.isfinite(slope) or not np.isfinite(intercept):
        return None
    slope = float(np.clip(slope, 0.2, 3.0))
    return LinearCalibratedRegressor(base_model, slope=slope, intercept=float(intercept))


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _apply_feature_selection(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    method: str,
    seed: int,
    output_dir: Path,
    *,
    mi_threshold: float = 0.01,
    mi_min_features: int = 20,
    rf_threshold: str = "median",
    fast: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[str, object]]:
    """Fit optional feature selection on the training split only.

    The selected column list is then applied to train/val/test. The selector
    never sees validation or test targets, which keeps model selection and final
    test evaluation clean.
    """
    method = method or "none"
    original_cols = list(X.columns)
    if method == "none":
        return X, original_cols, {
            "method": "none",
            "original_features": int(len(original_cols)),
            "selected_features": int(len(original_cols)),
            "dropped_features": 0,
            "selected_feature_csv": None,
        }

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X.iloc[train_idx])
    X_all = imputer.transform(X)
    selected_mask: np.ndarray
    scores: np.ndarray
    score_name: str
    fallback_used = False

    if method == "mi":
        scores = mutual_info_regression(
            X_train,
            y[train_idx],
            random_state=seed,
        )
        selected_mask = scores > mi_threshold
        min_features = max(1, min(int(mi_min_features), len(original_cols)))
        if int(selected_mask.sum()) < min_features:
            fallback_used = True
            order = np.argsort(scores)[::-1]
            selected_mask = np.zeros(len(original_cols), dtype=bool)
            selected_mask[order[:min_features]] = True
        score_name = "mutual_info"
    elif method == "rf_importance":
        estimator = RandomForestRegressor(
            n_estimators=120 if fast else 200,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        )
        selector = SelectFromModel(estimator, threshold=rf_threshold)
        selector.fit(X_train, y[train_idx])
        selected_mask = selector.get_support()
        scores = np.asarray(selector.estimator_.feature_importances_, dtype=float)
        score_name = "rf_importance"
        if not selected_mask.any():
            fallback_used = True
            order = np.argsort(scores)[::-1]
            selected_mask = np.zeros(len(original_cols), dtype=bool)
            selected_mask[order[: max(1, min(20, len(original_cols)))]] = True
    else:
        raise ValueError(f"Unknown feature selection method: {method!r}")

    selected_cols = [col for col, keep in zip(original_cols, selected_mask) if keep]
    X_selected = pd.DataFrame(X_all, columns=original_cols, index=X.index)[selected_cols]
    selection_table = pd.DataFrame(
        {
            "feature": original_cols,
            score_name: scores,
            "selected": selected_mask,
        }
    ).sort_values(score_name, ascending=False)
    selection_path = output_dir / "feature_selection.csv"
    selection_table.to_csv(selection_path, index=False, encoding="utf-8-sig")
    summary = {
        "method": method,
        "original_features": int(len(original_cols)),
        "selected_features": int(len(selected_cols)),
        "dropped_features": int(len(original_cols) - len(selected_cols)),
        "selected_feature_csv": str(selection_path),
        "fallback_used": bool(fallback_used),
    }
    if method == "mi":
        summary["mi_threshold"] = float(mi_threshold)
    if method == "rf_importance":
        summary["rf_threshold"] = str(rf_threshold)
    print(
        "feature selection: "
        f"{len(original_cols)} -> {len(selected_cols)} features kept "
        f"({method})"
    )
    return X_selected, selected_cols, summary


def _plot_predictions(predictions: pd.DataFrame, output_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 6))
    y_true = predictions["y_true"].to_numpy()
    y_pred = predictions["y_pred"].to_numpy()
    plt.scatter(y_true, y_pred, s=18, alpha=0.7)
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("Measured target")
    plt.ylabel("Predicted target")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def _save_feature_importance(model: object, feature_cols: list[str], output_path: Path) -> None:
    base_model = model
    if isinstance(model, Pipeline):
        base_model = model.named_steps.get("model", model)
    if not hasattr(base_model, "feature_importances_"):
        return
    importances = pd.DataFrame(
        {
            "feature": feature_cols,
            "importance": getattr(base_model, "feature_importances_"),
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv(output_path, index=False, encoding="utf-8-sig")


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata, target_col = _load_or_build_metadata(args, output_dir)
    metadata = _filter_metadata(metadata, args.view, args.plant, args.limit, args.seed)
    if metadata.empty:
        raise ValueError("No samples remain after filtering.")

    features_csv = Path(args.features_csv) if args.features_csv else output_dir / "features.csv"
    features = extract_features_for_metadata(
        metadata,
        features_csv,
        limit=0,
        force=args.force_features,
    )
    df = metadata.merge(features, on="image_path", how="inner")
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    if len(df) < 10:
        raise ValueError(f"Too few training rows after merge: {len(df)}")

    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    feature_set = getattr(args, "feature_set", "all")
    feature_cols = select_feature_columns(all_feature_cols, feature_set)
    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    split_csv = getattr(args, "split_csv", None)
    fold_id = getattr(args, "fold_id", "fold_1")
    if split_csv:
        train_idx, val_idx, test_idx = _indices_from_split_file(df, split_csv, fold_id)
    else:
        warnings.warn(
            "WARNING: running without --split-csv selects models using test metrics. "
            "This can leak evaluation information into model selection. Use --split-csv "
            "from splits.py for production evaluation.",
            UserWarning,
            stacklevel=2,
        )
        train_idx, test_idx = _train_test_indices(
            df,
            split=args.split,
            group_col=args.group_col,
            test_size=args.test_size,
            seed=args.seed,
        )
        val_idx = np.array([], dtype=int)

    X, feature_cols, feature_selection_summary = _apply_feature_selection(
        X,
        y,
        train_idx,
        method=getattr(args, "feature_selection", "none"),
        seed=args.seed,
        output_dir=output_dir,
        mi_threshold=float(getattr(args, "mi_threshold", 0.01)),
        mi_min_features=int(getattr(args, "mi_min_features", 20)),
        rf_threshold=str(getattr(args, "rf_selection_threshold", "median")),
        fast=bool(getattr(args, "fast", False)),
    )

    models = _make_models(
        args.seed,
        args.fast,
        n_features=len(feature_cols),
        include_stacking=bool(getattr(args, "include_stacking", False)),
    )
    metrics_rows: list[dict[str, object]] = []
    predictions_by_model: dict[str, pd.DataFrame] = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None
    include_calibration = bool(getattr(args, "include_calibration", False))

    def record_candidate(
        candidate_name: str,
        candidate_model: object,
        pred_train: np.ndarray,
        pred_val: np.ndarray,
        pred_test: np.ndarray,
    ) -> None:
        nonlocal best_name, best_rmse, best_model
        train_metrics = _evaluate(y[train_idx], pred_train)
        test_metrics = _evaluate(y[test_idx], pred_test)
        val_metrics = _evaluate(y[val_idx], pred_val) if len(val_idx) else None
        metrics_rows.append({"model": candidate_name, "split": "train", **train_metrics})
        if val_metrics is not None:
            metrics_rows.append({"model": candidate_name, "split": "val", **val_metrics})
        metrics_rows.append({"model": candidate_name, "split": "test", **test_metrics})

        pred_df = df.iloc[test_idx][
            ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant", "variety"]
            if "variety" in df.columns
            else ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant"]
        ].copy()
        pred_df["model"] = candidate_name
        pred_df["y_true"] = y[test_idx]
        pred_df["y_pred"] = pred_test
        pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
        predictions_by_model[candidate_name] = pred_df

        selection_metrics = val_metrics if val_metrics is not None else test_metrics
        if selection_metrics["rmse"] < best_rmse:
            best_rmse = selection_metrics["rmse"]
            best_name = candidate_name
            best_model = candidate_model

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X.iloc[train_idx], y[train_idx])
        pred_train = _predict_1d(model, X.iloc[train_idx])
        pred_test = _predict_1d(model, X.iloc[test_idx])
        pred_val = _predict_1d(model, X.iloc[val_idx]) if len(val_idx) else np.array([])
        record_candidate(name, model, pred_train, pred_val, pred_test)

        if include_calibration and len(val_idx):
            calibrated = _fit_linear_calibrator(model, pred_val, y[val_idx])
            if calibrated is not None:
                cal_name = f"{name}_calibrated"
                record_candidate(
                    cal_name,
                    calibrated,
                    _predict_1d(calibrated, X.iloc[train_idx]),
                    _predict_1d(calibrated, X.iloc[val_idx]),
                    _predict_1d(calibrated, X.iloc[test_idx]),
                )

    metrics = pd.DataFrame(metrics_rows)
    metrics_path = output_dir / "metrics.csv"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    all_predictions = pd.concat(predictions_by_model.values(), ignore_index=True)
    predictions_path = output_dir / "predictions.csv"
    all_predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    if best_name is None or best_model is None:
        raise RuntimeError("No model was trained.")
    joblib.dump(best_model, output_dir / "best_model.joblib")
    joblib.dump(
        {
            "model": best_model,
            "feature_cols": feature_cols,
            "target_column": str(target_col),
            "best_model": best_name,
            "feature_set": feature_set,
            "feature_selection": feature_selection_summary,
        },
        output_dir / "model_bundle.joblib",
    )
    best_predictions = predictions_by_model[best_name]
    _plot_predictions(
        best_predictions,
        output_dir / "pred_vs_true.png",
        f"Best model: {best_name}",
    )
    _save_feature_importance(best_model, feature_cols, output_dir / "feature_importance.csv")

    summary = {
        "target_column": str(target_col),
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "all_features": int(len(all_feature_cols)),
        "feature_set_features": int(feature_selection_summary["original_features"]),
        "feature_set": feature_set,
        "feature_selection": feature_selection_summary["method"],
        "selected_features": int(feature_selection_summary["selected_features"]),
        "dropped_features": int(feature_selection_summary["dropped_features"]),
        "feature_selection_csv": feature_selection_summary["selected_feature_csv"],
        "split": args.split,
        "split_csv": str(split_csv) if split_csv else None,
        "fold_id": fold_id if split_csv else None,
        "group_col": args.group_col if args.split == "group" else None,
        "best_model": best_name,
        "best_selection_rmse": best_rmse,
        "selection_split": "val" if split_csv else "test",
        "best_test_rmse": float(
            metrics[
                (metrics["model"] == best_name)
                & (metrics["split"] == "test")
            ]["rmse"].iloc[0]
        ),
        "metrics_csv": str(metrics_path),
        "predictions_csv": str(predictions_path),
    }
    with open(output_dir / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_column": str(target_col),
                "best_model": best_name,
                "feature_set": feature_set,
                "feature_cols": feature_cols,
                "feature_selection": feature_selection_summary,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTest metrics:")
    print(metrics[metrics["split"] == "test"].sort_values("rmse").to_string(index=False))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
