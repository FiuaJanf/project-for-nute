"""Final group-level ensemble experiment for true nitrogen level classification.

This script is intentionally narrower than the broad grid-search script. It
uses the already-cached all-view group features, adds cross-view dynamics and
the enhanced R3/PL1 hand features, then evaluates a fixed multi-scale SVC
ensemble on the existing 75/15/10 five-fold group split.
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
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import xgboost as xgb
except Exception:  # pragma: no cover - optional dependency
    xgb = None

try:
    import lightgbm as lgb
except Exception:  # pragma: no cover - optional dependency
    lgb = None

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover - optional dependency
    CatBoostClassifier = None

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import concentration_to_level, thresholds_from_train


DEFAULT_GROUP_FEATURES = (
    "outputs/group_aggregate_five_fold/leaf_nitrogen_all_views_plants/"
    "feature_all/fold_1/group_features.csv"
)
DEFAULT_ENHANCED_FEATURES = "outputs/nitrogen_level_classifier/enhanced_optimization/enhanced_features.csv"
DEFAULT_SPLIT_META = "outputs/splits/leaf_nitrogen_concentration_75_15_10/metadata_for_splitting.csv"
DEFAULT_SPLITS_DIR = "outputs/splits/leaf_nitrogen_concentration_75_15_10"
DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_ensemble_optimization"
LEVEL_NAMES = ["low", "medium", "high"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features", default=DEFAULT_GROUP_FEATURES)
    parser.add_argument("--enhanced-features", default=DEFAULT_ENHANCED_FEATURES)
    parser.add_argument(
        "--unet-features",
        default=None,
        help="Optional R3/PL1 threshold_unet feature CSV to merge as extra single-view features.",
    )
    parser.add_argument(
        "--unet-feature-mode",
        choices=["unet_only", "unet_delta", "all"],
        default="unet_only",
        help=(
            "Use only f_unet_* columns, f_unet_* plus f_udelta_* differences, "
            "or all f_* columns from --unet-features."
        ),
    )
    parser.add_argument(
        "--unet-merge-mode",
        choices=["single", "view_plant", "group_stats", "view_plant_stats"],
        default="single",
        help=(
            "How to merge --unet-features into group rows. single keeps the original "
            "R3/PL1-style first image per group; view_plant keeps separate view/plant blocks; "
            "group_stats aggregates all images per group; view_plant_stats does both."
        ),
    )
    parser.add_argument(
        "--feature-groups",
        default="all",
        help=(
            "Comma-separated feature groups to keep: raw,cross,enhanced,unet,all. "
            "Default all keeps the original behavior."
        ),
    )
    parser.add_argument("--split-meta", default=DEFAULT_SPLIT_META)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--svc-c-values",
        default="0.5,1.0,2.0",
        help="Comma-separated SVC C values for ensemble members.",
    )
    parser.add_argument(
        "--svc-k-values",
        default="160,320,600,1000,1400",
        help="Comma-separated SelectKBest feature counts for ensemble members.",
    )
    parser.add_argument(
        "--svc-gamma-values",
        default="scale",
        help="Comma-separated SVC gamma values. Use scale, auto, or numeric values.",
    )
    parser.add_argument(
        "--svc-member-types",
        choices=["regular", "ordinal", "both"],
        default="regular",
        help="Use ordinary multiclass SVC members, ordinal cumulative SVC members, or both.",
    )
    parser.add_argument(
        "--member-family",
        choices=["svc", "tree", "mixed"],
        default="svc",
        help="Candidate member pool: original SVC only, tree models only, or both.",
    )
    parser.add_argument(
        "--tree-models",
        default="extra_trees,random_forest,gb_depth1,gb_depth2,hist_gradient_boosting",
        help=(
            "Comma-separated tree/boosting models used when --member-family is tree or mixed. "
            "Supported extras include xgb_shallow,xgb_default,lgb_shallow,lgb_default,"
            "catboost_shallow,catboost_default."
        ),
    )
    parser.add_argument(
        "--tree-k-values",
        default="320,600,1000",
        help="Comma-separated SelectKBest feature counts for tree/boosting members.",
    )
    parser.add_argument(
        "--tree-estimators",
        type=int,
        default=240,
        help="Number of estimators for RandomForest/ExtraTrees/GradientBoosting members.",
    )
    parser.add_argument(
        "--random-subspace-count",
        type=int,
        default=0,
        help="Add this many random-subspace SVC members per C and random-subspace k value.",
    )
    parser.add_argument(
        "--random-subspace-k-values",
        default="600,1000",
        help="Comma-separated feature counts for optional random-subspace SVC members.",
    )
    return parser


def add_cross_view_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-feature view aggregates and growth-stage deltas."""
    feature_cols = [col for col in df.columns if "__f_" in col]
    features_by_name: dict[str, list[str]] = {}
    for col in feature_cols:
        _, feature_name = col.split("__", 1)
        features_by_name.setdefault(feature_name, []).append(col)

    added: dict[str, pd.Series] = {}
    for feature_name, cols in features_by_name.items():
        values = df[cols]
        added[f"AGG__{feature_name}__mean"] = values.mean(axis=1, skipna=True)
        added[f"AGG__{feature_name}__std"] = values.std(axis=1, skipna=True)
        added[f"AGG__{feature_name}__range"] = (
            values.max(axis=1, skipna=True) - values.min(axis=1, skipna=True)
        )

        view_means: dict[str, pd.Series] = {}
        for view in ["R1", "R3", "V5", "V10"]:
            view_cols = [col for col in cols if col.startswith(f"{view}_")]
            if view_cols:
                view_means[view] = df[view_cols].mean(axis=1, skipna=True)
                added[f"VIEW_{view}__{feature_name}__mean"] = view_means[view]

        for later, earlier in [("R3", "R1"), ("V5", "R1"), ("V10", "R1"), ("V10", "R3")]:
            if later in view_means and earlier in view_means:
                added[f"DELTA_{later}_minus_{earlier}__{feature_name}"] = (
                    view_means[later] - view_means[earlier]
                )

    return pd.concat([df, pd.DataFrame(added)], axis=1)


def merge_enhanced_single_view_features(
    df: pd.DataFrame,
    enhanced_features_csv: str | Path,
    split_meta_csv: str | Path,
) -> pd.DataFrame:
    enhanced_path = Path(enhanced_features_csv)
    meta_path = Path(split_meta_csv)
    if not enhanced_path.exists():
        raise FileNotFoundError(f"Missing enhanced features: {enhanced_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing split metadata: {meta_path}")

    enhanced = pd.read_csv(enhanced_path)
    split_meta = pd.read_csv(meta_path, usecols=["image_path", "group_plot_rep_n"])
    enhanced = enhanced.merge(split_meta, on="image_path", how="left")
    enhanced_cols = [col for col in enhanced.columns if col.startswith("f_")]
    enhanced_group = (
        enhanced[["group_plot_rep_n", *enhanced_cols]]
        .dropna(subset=["group_plot_rep_n"])
        .drop_duplicates("group_plot_rep_n")
        .rename(columns={col: f"ENH_R3PL1__{col}" for col in enhanced_cols})
    )
    return df.merge(enhanced_group, on="group_plot_rep_n", how="left")


def merge_unet_single_view_features(
    df: pd.DataFrame,
    unet_features_csv: str | Path,
    split_meta_csv: str | Path,
    mode: str = "unet_only",
    merge_mode: str = "single",
) -> pd.DataFrame:
    unet_path = Path(unet_features_csv)
    meta_path = Path(split_meta_csv)
    if not unet_path.exists():
        raise FileNotFoundError(f"Missing U-Net features: {unet_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing split metadata: {meta_path}")

    unet = pd.read_csv(unet_path)
    split_meta = pd.read_csv(meta_path, usecols=["image_path", "group_plot_rep_n", "view", "plant"])
    unet = unet.merge(split_meta, on="image_path", how="left")
    if mode == "unet_only":
        unet_cols = [col for col in unet.columns if col.startswith("f_unet_")]
    elif mode == "unet_delta":
        raw_unet_cols = [col for col in unet.columns if col.startswith("f_unet_")]
        delta_cols: list[str] = []
        for unet_col in raw_unet_cols:
            suffix = unet_col[len("f_unet_") :]
            base_col = f"f_{suffix}"
            if base_col in unet.columns:
                delta_col = f"f_udelta_{suffix}"
                unet[delta_col] = pd.to_numeric(unet[unet_col], errors="coerce") - pd.to_numeric(
                    unet[base_col],
                    errors="coerce",
                )
                delta_cols.append(delta_col)
        unet_cols = raw_unet_cols + delta_cols
    else:
        unet_cols = [col for col in unet.columns if col.startswith("f_")]
    if not unet_cols:
        raise ValueError(f"No usable U-Net feature columns found in {unet_path}")

    if merge_mode == "single":
        unet_group = (
            unet[["group_plot_rep_n", *unet_cols]]
            .dropna(subset=["group_plot_rep_n"])
            .drop_duplicates("group_plot_rep_n")
            .rename(columns={col: f"UNET_R3PL1__{col}" for col in unet_cols})
        )
        return df.merge(unet_group, on="group_plot_rep_n", how="left")

    merged = df
    if merge_mode in {"view_plant", "view_plant_stats"}:
        view_parts: list[pd.DataFrame] = []
        for (view, plant), sub in unet.dropna(subset=["group_plot_rep_n"]).groupby(["view", "plant"]):
            plant_label = str(int(plant)) if float(plant).is_integer() else str(plant)
            prefix = f"UNET_{view}P{plant_label}__"
            grouped = (
                sub[["group_plot_rep_n", *unet_cols]]
                .groupby("group_plot_rep_n", as_index=False)
                .mean(numeric_only=True)
                .rename(columns={col: f"{prefix}{col}" for col in unet_cols})
            )
            view_parts.append(grouped)
        for part in view_parts:
            merged = merged.merge(part, on="group_plot_rep_n", how="left")

    if merge_mode in {"group_stats", "view_plant_stats"}:
        base = unet[["group_plot_rep_n", *unet_cols]].dropna(subset=["group_plot_rep_n"])
        means = base.groupby("group_plot_rep_n", as_index=False)[unet_cols].mean(numeric_only=True)
        means = means.rename(columns={col: f"UNET_AGG__{col}__mean" for col in unet_cols})
        stds = base.groupby("group_plot_rep_n", as_index=False)[unet_cols].std(numeric_only=True)
        stds = stds.rename(columns={col: f"UNET_AGG__{col}__std" for col in unet_cols})
        mins = base.groupby("group_plot_rep_n", as_index=False)[unet_cols].min(numeric_only=True)
        maxs = base.groupby("group_plot_rep_n", as_index=False)[unet_cols].max(numeric_only=True)
        ranges = maxs.copy()
        ranges[unet_cols] = maxs[unet_cols] - mins[unet_cols]
        ranges = ranges.rename(columns={col: f"UNET_AGG__{col}__range" for col in unet_cols})
        for part in [means, stds, ranges]:
            merged = merged.merge(part, on="group_plot_rep_n", how="left")

    return merged


def build_enriched_group_features(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(args.group_features)
    if "target" not in df.columns or "group_plot_rep_n" not in df.columns:
        raise ValueError("Group feature CSV must contain target and group_plot_rep_n.")
    df = add_cross_view_features(df)
    df = merge_enhanced_single_view_features(df, args.enhanced_features, args.split_meta)
    unet_features = getattr(args, "unet_features", None)
    if unet_features:
        df = merge_unet_single_view_features(
            df,
            unet_features,
            args.split_meta,
            getattr(args, "unet_feature_mode", "unet_only"),
            getattr(args, "unet_merge_mode", "single"),
        )
    feature_cols = [
        col
        for col in df.columns
        if (
            "__f_" in col
            or col.startswith(("AGG__f_", "VIEW_", "DELTA_", "ENH_R3PL1__f_", "UNET_"))
        )
        and col != "group_plot_rep_n"
    ]
    requested_groups = set(
        _parse_str_list(getattr(args, "feature_groups", "all"), ["all"])
    )
    if "all" not in requested_groups:
        allowed = {
            "raw": lambda col: "__f_" in col
            and not col.startswith(("AGG__", "VIEW_", "DELTA_", "ENH_R3PL1__", "UNET_R3PL1__")),
            "cross": lambda col: col.startswith(("AGG__", "VIEW_", "DELTA_")),
            "enhanced": lambda col: col.startswith("ENH_R3PL1__"),
            "unet": lambda col: col.startswith("UNET_"),
        }
        unknown = sorted(requested_groups.difference(allowed))
        if unknown:
            raise ValueError(f"Unknown feature group(s): {unknown}")
        feature_cols = [
            col
            for col in feature_cols
            if any(allowed[group](col) for group in requested_groups)
        ]
        if not feature_cols:
            raise ValueError(f"No features remain after --feature-groups={args.feature_groups}")
    return df.dropna(subset=["target"]).reset_index(drop=True), feature_cols


def _parse_float_list(values: str | None, default: list[float]) -> list[float]:
    if not values:
        return default
    return [float(item.strip()) for item in values.split(",") if item.strip()]


def _parse_int_list(values: str | None, default: list[int]) -> list[int]:
    if not values:
        return default
    return [int(item.strip()) for item in values.split(",") if item.strip()]


def _parse_str_list(values: str | None, default: list[str]) -> list[str]:
    if not values:
        return default
    return [item.strip() for item in values.split(",") if item.strip()]


def _parse_gamma(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    return float(value)


def member_specs(args: argparse.Namespace | None = None) -> list[dict[str, float | int | str]]:
    c_values = _parse_float_list(
        getattr(args, "svc_c_values", None) if args is not None else None,
        [0.5, 1.0, 2.0],
    )
    k_values = _parse_int_list(
        getattr(args, "svc_k_values", None) if args is not None else None,
        [160, 320, 600, 1000, 1400],
    )
    gamma_values = _parse_str_list(
        getattr(args, "svc_gamma_values", None) if args is not None else None,
        ["scale"],
    )
    family = getattr(args, "member_family", "svc") if args is not None else "svc"
    specs: list[dict[str, float | int | str]] = []
    if family in {"svc", "mixed"}:
        svc_member_types = getattr(args, "svc_member_types", "regular") if args is not None else "regular"
        if svc_member_types in {"regular", "both"}:
            for c_value in c_values:
                for k in k_values:
                    for gamma_value in gamma_values:
                        gamma_label = str(gamma_value).replace(".", "p")
                        specs.append(
                            {
                                "name": f"svc_c{c_value}_g{gamma_label}_f{k}",
                                "kind": "svc",
                                "C": c_value,
                                "gamma": gamma_value,
                                "k": k,
                            }
                        )
        if svc_member_types in {"ordinal", "both"}:
            for c_value in c_values:
                for k in k_values:
                    for gamma_value in gamma_values:
                        gamma_label = str(gamma_value).replace(".", "p")
                        specs.append(
                            {
                                "name": f"ordinal_svc_c{c_value}_g{gamma_label}_f{k}",
                                "kind": "ordinal_svc",
                                "C": c_value,
                                "gamma": gamma_value,
                                "k": k,
                            }
                        )
        random_count = int(getattr(args, "random_subspace_count", 0) if args is not None else 0)
        if random_count > 0:
            random_k_values = _parse_int_list(
                getattr(args, "random_subspace_k_values", None) if args is not None else None,
                [600, 1000],
            )
            for c_value in c_values:
                for k in random_k_values:
                    for subspace_idx in range(random_count):
                        for gamma_value in gamma_values:
                            gamma_label = str(gamma_value).replace(".", "p")
                            specs.append(
                                {
                                    "name": f"svc_random{subspace_idx}_c{c_value}_g{gamma_label}_f{k}",
                                    "kind": "svc_random",
                                    "C": c_value,
                                    "gamma": gamma_value,
                                    "k": k,
                                    "subspace_index": subspace_idx,
                                }
                            )
    if family in {"tree", "mixed"}:
        tree_models = _parse_str_list(
            getattr(args, "tree_models", None) if args is not None else None,
            ["extra_trees", "random_forest", "gb_depth1", "gb_depth2", "hist_gradient_boosting"],
        )
        tree_k_values = _parse_int_list(
            getattr(args, "tree_k_values", None) if args is not None else None,
            [320, 600, 1000],
        )
        tree_estimators = int(getattr(args, "tree_estimators", 240) if args is not None else 240)
        for model_name in tree_models:
            for k in tree_k_values:
                specs.append(
                    {
                        "name": f"{model_name}_f{k}",
                        "kind": model_name,
                        "k": k,
                        "tree_estimators": tree_estimators,
                    }
                )
    return specs


class RandomSubspaceSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k: int, seed: int = 42) -> None:
        self.k = k
        self.seed = seed

    def fit(self, X, y=None):
        n_features = int(X.shape[1])
        k = max(1, min(int(self.k), n_features))
        rng = np.random.default_rng(int(self.seed))
        self.indices_ = np.sort(rng.choice(n_features, size=k, replace=False))
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.indices_]


class OrdinalSVC(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        C: float = 1.0,
        gamma: str | float = "scale",
        class_weight: str | dict | None = "balanced",
        random_state: int | None = None,
    ) -> None:
        self.C = C
        self.gamma = gamma
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.classes_ = np.asarray([0, 1, 2], dtype=int)
        self.models_ = []
        for boundary in [1, 2]:
            binary_y = (y >= boundary).astype(int)
            model = SVC(
                C=float(self.C),
                gamma=self.gamma,
                class_weight=self.class_weight,
                random_state=self.random_state,
            )
            model.fit(X, binary_y)
            self.models_.append(model)
        return self

    def _binary_decisions(self, X) -> tuple[np.ndarray, np.ndarray]:
        d1 = np.asarray(self.models_[0].decision_function(X), dtype=float)
        d2 = np.asarray(self.models_[1].decision_function(X), dtype=float)
        return d1, d2

    def decision_function(self, X):
        d1, d2 = self._binary_decisions(X)
        return np.column_stack([-d1, d1 - d2, d2])

    def predict(self, X):
        d1, d2 = self._binary_decisions(X)
        return ((d1 >= 0).astype(int) + (d2 >= 0).astype(int)).astype(int)


def build_member(spec: dict[str, float | int | str], n_features: int, seed: int) -> Pipeline:
    k = max(1, min(int(spec["k"]), n_features))
    kind = str(spec.get("kind", "svc"))
    tree_estimators = int(spec.get("tree_estimators", 240))
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if kind in {"svc", "svc_random"}:
        if kind == "svc_random":
            subspace_idx = int(spec.get("subspace_index", 0))
            steps.append(("selector", RandomSubspaceSelector(k=k, seed=seed + 1009 * subspace_idx)))
        else:
            steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(("scaler", StandardScaler()))
        steps.append(
            (
                "model",
                SVC(
                    C=float(spec["C"]),
                    gamma=_parse_gamma(str(spec.get("gamma", "scale"))),
                    class_weight="balanced",
                    decision_function_shape="ovr",
                    random_state=seed,
                ),
            )
        )
    elif kind == "extra_trees":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=tree_estimators,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "random_forest":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                RandomForestClassifier(
                    n_estimators=tree_estimators,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "gb_depth1":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=tree_estimators,
                    learning_rate=0.035,
                    max_depth=1,
                    min_samples_leaf=5,
                    subsample=0.85,
                    random_state=seed,
                ),
            )
        )
    elif kind == "gb_depth2":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=max(80, int(tree_estimators * 0.75)),
                    learning_rate=0.035,
                    max_depth=2,
                    min_samples_leaf=5,
                    subsample=0.85,
                    random_state=seed,
                ),
            )
        )
    elif kind == "hist_gradient_boosting":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=tree_estimators,
                    learning_rate=0.035,
                    max_leaf_nodes=15,
                    min_samples_leaf=8,
                    l2_regularization=0.1,
                    random_state=seed,
                ),
            )
        )
    elif kind == "xgb_shallow":
        if xgb is None:
            raise ImportError("xgboost is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                xgb.XGBClassifier(
                    n_estimators=tree_estimators,
                    learning_rate=0.06,
                    max_depth=2,
                    subsample=0.9,
                    colsample_bytree=0.85,
                    reg_lambda=1.5,
                    reg_alpha=0.1,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=seed,
                    verbosity=0,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "xgb_default":
        if xgb is None:
            raise ImportError("xgboost is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                xgb.XGBClassifier(
                    n_estimators=tree_estimators,
                    learning_rate=0.045,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    reg_alpha=0.2,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=seed,
                    verbosity=0,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "lgb_shallow":
        if lgb is None:
            raise ImportError("lightgbm is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                lgb.LGBMClassifier(
                    n_estimators=tree_estimators,
                    learning_rate=0.06,
                    num_leaves=7,
                    max_depth=2,
                    subsample=0.9,
                    colsample_bytree=0.85,
                    reg_lambda=1.5,
                    reg_alpha=0.1,
                    class_weight="balanced",
                    random_state=seed,
                    verbosity=-1,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "lgb_default":
        if lgb is None:
            raise ImportError("lightgbm is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                lgb.LGBMClassifier(
                    n_estimators=tree_estimators,
                    learning_rate=0.045,
                    num_leaves=15,
                    max_depth=4,
                    subsample=0.85,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    reg_alpha=0.2,
                    class_weight="balanced",
                    random_state=seed,
                    verbosity=-1,
                    n_jobs=1,
                ),
            )
        )
    elif kind == "catboost_shallow":
        if CatBoostClassifier is None:
            raise ImportError("catboost is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                CatBoostClassifier(
                    iterations=tree_estimators,
                    learning_rate=0.055,
                    depth=2,
                    l2_leaf_reg=5.0,
                    loss_function="MultiClass",
                    eval_metric="Accuracy",
                    random_seed=seed,
                    allow_writing_files=False,
                    verbose=False,
                    thread_count=1,
                ),
            )
        )
    elif kind == "catboost_default":
        if CatBoostClassifier is None:
            raise ImportError("catboost is not installed.")
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(
            (
                "model",
                CatBoostClassifier(
                    iterations=tree_estimators,
                    learning_rate=0.04,
                    depth=4,
                    l2_leaf_reg=8.0,
                    random_strength=0.7,
                    bootstrap_type="Bayesian",
                    bagging_temperature=0.8,
                    loss_function="MultiClass",
                    eval_metric="Accuracy",
                    random_seed=seed,
                    allow_writing_files=False,
                    verbose=False,
                    thread_count=1,
                ),
            )
        )
    elif kind == "ordinal_svc":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=k)))
        steps.append(("scaler", StandardScaler()))
        steps.append(
            (
                "model",
                OrdinalSVC(
                    C=float(spec["C"]),
                    gamma=_parse_gamma(str(spec.get("gamma", "scale"))),
                    class_weight="balanced",
                    random_state=seed,
                ),
            )
        )
    else:
        raise ValueError(f"Unknown member kind: {kind}")
    return Pipeline(
        steps
    )


def _classes_from_model(model: object) -> np.ndarray:
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        classes = getattr(model.named_steps.get("model"), "classes_", None)
    if classes is None:
        return np.arange(3)
    return np.asarray(classes, dtype=int)


def raw_member_scores(model: object, X: pd.DataFrame, n_classes: int = 3) -> np.ndarray:
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
    elif hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        classes = _classes_from_model(model)
        scores = np.zeros((len(X), n_classes), dtype=float)
        for src_idx, cls in enumerate(classes):
            if 0 <= int(cls) < n_classes:
                scores[:, int(cls)] = proba[:, src_idx]
    else:
        pred = np.asarray(model.predict(X), dtype=int).ravel()
        scores = np.zeros((len(X), n_classes), dtype=float)
        scores[np.arange(len(pred)), pred] = 1.0
    if scores.ndim == 1:
        scores = np.vstack([-scores, scores]).T
    if scores.shape[1] != n_classes:
        fixed = np.zeros((scores.shape[0], n_classes), dtype=float)
        fixed[:, : min(n_classes, scores.shape[1])] = scores[:, : min(n_classes, scores.shape[1])]
        scores = fixed
    return scores


def normalized_member_scores(
    model: object,
    X: pd.DataFrame,
    score_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    scores = raw_member_scores(model, X)
    if score_scale is None:
        score_scale = scores.std(axis=0)
        score_scale[score_scale == 0] = 1.0
    return scores / score_scale, score_scale


def hard_vote(predictions: list[np.ndarray]) -> np.ndarray:
    stacked = np.vstack([np.asarray(pred).ravel() for pred in predictions]).T.astype(int)
    out = []
    for row in stacked:
        counts = np.bincount(row, minlength=3)
        out.append(int(np.argmax(counts)))
    return np.asarray(out, dtype=int)


def soft_decision_vote(scores: list[np.ndarray], selected: list[int] | None = None) -> np.ndarray:
    if selected is None:
        selected = list(range(len(scores)))
    return np.argmax(np.mean([scores[idx] for idx in selected], axis=0), axis=1).astype(int)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)
    y_train = concentration_to_level(y_reg[train_idx], *thresholds)
    y_val = concentration_to_level(y_reg[val_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)
    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    val_predictions: list[np.ndarray] = []
    test_predictions: list[np.ndarray] = []
    val_scores: list[np.ndarray] = []
    test_scores: list[np.ndarray] = []
    member_val_f1: list[tuple[float, int, str]] = []

    for idx, spec in enumerate(member_specs(args)):
        model = build_member(spec, len(feature_cols), args.seed + fold * 100 + idx)
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        pred_val = fitted.predict(X_val)
        pred_test = fitted.predict(X_test)
        val_predictions.append(pred_val)
        test_predictions.append(pred_test)
        member_val_f1.append((f1_score(y_val, pred_val, average="macro"), idx, str(spec["name"])))

        val_score, score_scale = normalized_member_scores(fitted, X_val)
        test_score, _ = normalized_member_scores(fitted, X_test, score_scale)
        val_scores.append(val_score)
        test_scores.append(test_score)

    member_val_f1.sort(reverse=True)
    ensemble_defs: list[tuple[str, np.ndarray, np.ndarray]] = [
        ("soft_all", soft_decision_vote(val_scores), soft_decision_vote(test_scores)),
        ("hard_all", hard_vote(val_predictions), hard_vote(test_predictions)),
    ]
    for top_n in [3, 5, 7, 9]:
        selected = [idx for _, idx, _ in member_val_f1[:top_n]]
        ensemble_defs.append(
            (
                f"soft_val_top{top_n}",
                soft_decision_vote(val_scores, selected),
                soft_decision_vote(test_scores, selected),
            )
        )

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for name, pred_val, pred_test in ensemble_defs:
        row = {
            "fold": fold,
            "model": name,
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
                        "model": name,
                        "true_level": LEVEL_NAMES[true_idx],
                        "pred_level": LEVEL_NAMES[pred_idx],
                        "count": int(cm[true_idx, pred_idx]),
                    }
                )
    return fold_rows, confusion_rows


def summarize(fold_rows: list[dict[str, object]]) -> pd.DataFrame:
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
    return means.merge(stds, on="model", how="left").sort_values(
        ["val_macro_f1", "test_macro_f1"], ascending=False
    )


def fit_final_members(
    df: pd.DataFrame,
    feature_cols: list[str],
    args: argparse.Namespace,
) -> dict[str, object]:
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg, threshold_args)
    y = concentration_to_level(y_reg, *thresholds)
    X = df[feature_cols]

    entries = []
    for idx, spec in enumerate(member_specs(args)):
        model = build_member(spec, len(feature_cols), args.seed + idx)
        model.fit(X, y)
        entries.append({"spec": spec, "model": model})
    return {
        "entries": entries,
        "feature_cols": feature_cols,
        "thresholds": [float(thresholds[0]), float(thresholds[1])],
        "target_column": "Leaf nitrogen concentration",
        "label_mode": "quantile_group_ensemble",
        "class_names": LEVEL_NAMES,
        "prediction_rule": "Average normalized SVC decision_function scores across all members.",
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, feature_cols = build_enriched_group_features(args)
    df.to_csv(output_dir / "enriched_group_features.csv", index=False, encoding="utf-8-sig")

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for fold in range(1, args.n_folds + 1):
        print(f"Evaluating fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows = evaluate_fold(df, feature_cols, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows).reset_index(drop=True)
    confusion = pd.DataFrame(confusion_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    final_bundle = fit_final_members(df, feature_cols, args)
    joblib.dump(final_bundle, output_dir / "final_group_ensemble_bundle.joblib")

    best_by_validation = summary.iloc[0].to_dict()
    best_observed_test = summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict()
    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "member_count": int(len(member_specs(args))),
        "best_by_validation": best_by_validation,
        "best_observed_test": best_observed_test,
        "strict_selection_note": "Use best_by_validation for the fair model-selection number.",
        "best_observed_note": "best_observed_test is reported as an exploratory upper-bound among fixed ensemble variants.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "feature_csv": str(output_dir / "enriched_group_features.csv"),
        "model_bundle": str(output_dir / "final_group_ensemble_bundle.joblib"),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nFinal group ensemble summary:")
    print(
        summary[
            [
                "model",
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
