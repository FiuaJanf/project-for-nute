"""Run focused NUtE booster experiments on the current V10/PL1 feature table.

The existing main result uses V10/PL1 enhanced RGB phenotype features with an
ExtraTrees model selected by mean validation RMSE across the five fixed folds.
This script keeps the same split discipline and compares stronger tabular
boosting baselines (LightGBM, XGBoost, CatBoost) plus tuned tree ensembles.

Outputs are written under outputs/target_probe/ and are ignored by git.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_regression

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


try:  # Optional dependency installed on the project machine.
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None

try:  # Optional dependency installed on the project machine.
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None

try:  # Optional dependency installed on the project machine.
    from catboost import CatBoostRegressor
except Exception:  # pragma: no cover
    CatBoostRegressor = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FEATURES = (
    PROJECT_ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache/features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs/target_probe/nute_611_booster_experiments_v10_pl1"

CLASS_LABELS = [0, 1, 2]
INT_TO_LABEL = {0: "low", 1: "medium", 2: "high"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a smaller candidate set for smoke tests.",
    )
    parser.add_argument(
        "--models",
        default="",
        help=(
            "Optional comma-separated candidate names to run. "
            "Use this to run slow booster families in smaller batches."
        ),
    )
    parser.add_argument(
        "--save-final-model-dir",
        default="",
        help="Optional directory for a final all-sample model bundle.",
    )
    parser.add_argument(
        "--final-model-name",
        default="extra_trees_1000_mf040_leaf1",
        help="Candidate name to train when --save-final-model-dir is supplied.",
    )
    parser.add_argument(
        "--only-save-final-model",
        action="store_true",
        help="Skip cross-validation and only train the final all-sample bundle.",
    )
    return parser


def normalize_path_series(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def finite_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan)
    return out


def make_pipeline(model: object) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def make_select_pipeline(k: int, model: object) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(score_func=f_regression, k=k)),
            ("model", model),
        ]
    )


def make_candidates(seed: int, quick: bool) -> dict[str, object]:
    """Return fixed algorithm-family candidates.

    These are safe to compare by the project's global validation-selection rule:
    the model family is fixed before seeing fold test labels.
    """
    candidates: dict[str, object] = {
        "baseline_extra_trees_120": ExtraTreesRegressor(
            n_estimators=120,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "extra_trees_500_sqrt_leaf1": ExtraTreesRegressor(
            n_estimators=500,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=1,
        ),
        "extra_trees_700_mf040_leaf1": ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=1,
            max_features=0.40,
            min_samples_leaf=1,
        ),
        "extra_trees_700_mf030_leaf1": ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=1,
            max_features=0.30,
            min_samples_leaf=1,
        ),
        "extra_trees_700_mf050_leaf1": ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=1,
            max_features=0.50,
            min_samples_leaf=1,
        ),
        "extra_trees_1000_mf040_leaf1": ExtraTreesRegressor(
            n_estimators=1000,
            random_state=seed,
            n_jobs=1,
            max_features=0.40,
            min_samples_leaf=1,
        ),
        "extra_trees_700_mf040_leaf2": ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=1,
            max_features=0.40,
            min_samples_leaf=2,
        ),
        "extra_trees_700_mf040_leaf1_bootstrap": ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=1,
            max_features=0.40,
            min_samples_leaf=1,
            bootstrap=True,
            max_samples=0.85,
        ),
        "select100_extra_trees_700_mf040_leaf1": make_select_pipeline(
            100,
            ExtraTreesRegressor(
                n_estimators=700,
                random_state=seed,
                n_jobs=1,
                max_features=0.40,
                min_samples_leaf=1,
            ),
        ),
        "select200_extra_trees_700_mf040_leaf1": make_select_pipeline(
            200,
            ExtraTreesRegressor(
                n_estimators=700,
                random_state=seed,
                n_jobs=1,
                max_features=0.40,
                min_samples_leaf=1,
            ),
        ),
        "select350_extra_trees_700_mf040_leaf1": make_select_pipeline(
            350,
            ExtraTreesRegressor(
                n_estimators=700,
                random_state=seed,
                n_jobs=1,
                max_features=0.40,
                min_samples_leaf=1,
            ),
        ),
        "random_forest_500_sqrt_leaf1": RandomForestRegressor(
            n_estimators=500,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=1,
        ),
        "hist_gbdt_300_l2_010_leaf8": make_pipeline(
            HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.030,
                l2_regularization=0.10,
                max_leaf_nodes=15,
                min_samples_leaf=8,
                random_state=seed,
            )
        ),
        "hist_gbdt_500_l2_050_leaf12": make_pipeline(
            HistGradientBoostingRegressor(
                max_iter=500,
                learning_rate=0.020,
                l2_regularization=0.50,
                max_leaf_nodes=15,
                min_samples_leaf=12,
                random_state=seed,
            )
        ),
    }

    if LGBMRegressor is not None:
        candidates.update(
            {
                "lightgbm_leaves15_l2": make_pipeline(
                    LGBMRegressor(
                        n_estimators=450,
                        learning_rate=0.030,
                        num_leaves=15,
                        min_child_samples=12,
                        subsample=0.85,
                        colsample_bytree=0.75,
                        reg_alpha=0.05,
                        reg_lambda=3.0,
                        random_state=seed,
                        n_jobs=1,
                        verbosity=-1,
                        force_col_wise=True,
                    )
                ),
                "lightgbm_leaves31_l2": make_pipeline(
                    LGBMRegressor(
                        n_estimators=500,
                        learning_rate=0.025,
                        num_leaves=31,
                        min_child_samples=20,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_alpha=0.10,
                        reg_lambda=5.0,
                        random_state=seed,
                        n_jobs=1,
                        verbosity=-1,
                        force_col_wise=True,
                    )
                ),
                "lightgbm_depth3_l2": make_pipeline(
                    LGBMRegressor(
                        n_estimators=550,
                        learning_rate=0.025,
                        max_depth=3,
                        num_leaves=7,
                        min_child_samples=8,
                        subsample=0.90,
                        colsample_bytree=0.80,
                        reg_alpha=0.05,
                        reg_lambda=2.0,
                        random_state=seed,
                        n_jobs=1,
                        verbosity=-1,
                        force_col_wise=True,
                    )
                ),
            }
        )

    if XGBRegressor is not None:
        candidates.update(
            {
                "xgboost_depth2_l2": make_pipeline(
                    XGBRegressor(
                        n_estimators=450,
                        learning_rate=0.030,
                        max_depth=2,
                        min_child_weight=3.0,
                        subsample=0.85,
                        colsample_bytree=0.75,
                        reg_alpha=0.05,
                        reg_lambda=4.0,
                        objective="reg:squarederror",
                        tree_method="hist",
                        random_state=seed,
                        n_jobs=1,
                        verbosity=0,
                    )
                ),
                "xgboost_depth3_l2": make_pipeline(
                    XGBRegressor(
                        n_estimators=500,
                        learning_rate=0.025,
                        max_depth=3,
                        min_child_weight=5.0,
                        subsample=0.85,
                        colsample_bytree=0.80,
                        reg_alpha=0.10,
                        reg_lambda=6.0,
                        objective="reg:squarederror",
                        tree_method="hist",
                        random_state=seed,
                        n_jobs=1,
                        verbosity=0,
                    )
                ),
            }
        )

    if CatBoostRegressor is not None:
        candidates.update(
            {
                "catboost_depth4_l2": make_pipeline(
                    CatBoostRegressor(
                        iterations=450,
                        learning_rate=0.030,
                        depth=4,
                        l2_leaf_reg=8.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=1,
                    )
                ),
                "catboost_depth5_l2": make_pipeline(
                    CatBoostRegressor(
                        iterations=550,
                        learning_rate=0.025,
                        depth=5,
                        l2_leaf_reg=12.0,
                        loss_function="RMSE",
                        random_seed=seed,
                        verbose=False,
                        allow_writing_files=False,
                        thread_count=1,
                    )
                ),
            }
        )

    if quick:
        keep = [
            "baseline_extra_trees_120",
            "extra_trees_500_sqrt_leaf1",
            "hist_gbdt_300_l2_010_leaf8",
            "lightgbm_leaves15_l2",
            "xgboost_depth2_l2",
            "catboost_depth4_l2",
        ]
        candidates = {name: model for name, model in candidates.items() if name in keep}

    return candidates


def load_fold_data(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    fold: int,
    view: str,
    plant: str,
    target: str,
) -> pd.DataFrame:
    split_path = splits_dir / f"fold_{fold}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing split file: {split_path}")

    split = pd.read_csv(split_path)
    fold_col = f"fold_{fold}"
    if fold_col not in split.columns:
        raise ValueError(f"{split_path} is missing {fold_col}")
    if target not in split.columns:
        raise ValueError(f"{split_path} is missing target column {target!r}")

    split = split[
        split["view"].astype(str).str.upper().eq(view.upper())
        & split["plant"].astype(str).eq(str(plant))
    ].copy()
    split["image_path_key"] = normalize_path_series(split["image_path"])

    merged = split.merge(features, on="image_path_key", how="inner", suffixes=("", "_feature"))
    merged = merged.dropna(subset=[target]).reset_index(drop=True)
    merged = finite_frame(merged, feature_cols)
    if merged.empty:
        raise ValueError(f"No rows after merging fold {fold}.")
    return merged


def load_all_view_data(
    features: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    view: str,
    plant: str,
    target: str,
) -> pd.DataFrame:
    """Use fold_1 split file as the metadata table and train on all V10/PL1 rows."""
    split_path = splits_dir / "fold_1.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing metadata/split file: {split_path}")
    split = pd.read_csv(split_path)
    if target not in split.columns:
        raise ValueError(f"{split_path} is missing target column {target!r}")
    split = split[
        split["view"].astype(str).str.upper().eq(view.upper())
        & split["plant"].astype(str).eq(str(plant))
    ].copy()
    split["image_path_key"] = normalize_path_series(split["image_path"])
    merged = split.merge(features, on="image_path_key", how="inner", suffixes=("", "_feature"))
    merged = merged.dropna(subset=[target]).reset_index(drop=True)
    return finite_frame(merged, feature_cols)


def record_prediction_rows(
    df: pd.DataFrame,
    indices: np.ndarray,
    fold: int,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    base_cols = [
        "sample_id",
        "image_path",
        "group_plot_rep_n",
        "variety",
        "nitrogen",
        "view",
        "plant",
    ]
    cols = [col for col in base_cols if col in df.columns]
    out = df.iloc[indices][cols].copy()
    out["fold"] = fold
    out["model"] = model_name
    out["y_true"] = y_true
    out["y_pred"] = y_pred
    out["residual"] = out["y_pred"] - out["y_true"]
    return out


def add_fixed_blends(
    fold: int,
    split_name: str,
    split_indices: np.ndarray,
    df: pd.DataFrame,
    y_split: np.ndarray,
    pred_store: dict[str, dict[str, np.ndarray]],
    blend_specs: dict[str, list[str]],
    rows: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
) -> None:
    for blend_name, members in blend_specs.items():
        if not all(member in pred_store for member in members):
            continue
        preds = [pred_store[member][split_name] for member in members]
        blend_pred = np.mean(np.vstack(preds), axis=0)
        metric = evaluate(y_split, blend_pred)
        rows.append(
            {
                "fold": fold,
                "model": blend_name,
                "model_type": "fixed_blend",
                "split": split_name,
                **metric,
            }
        )
        if split_name == "test":
            prediction_frames.append(
                record_prediction_rows(df, split_indices, fold, blend_name, y_split, blend_pred)
            )


def summarize_models(metrics: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    records: list[dict[str, object]] = []
    for (model, model_type), sub in metrics.groupby(["model", "model_type"]):
        val = sub[sub["split"].eq("val")][["mae", "rmse", "r2"]].apply(pd.to_numeric, errors="coerce")
        test = sub[sub["split"].eq("test")][["mae", "rmse", "r2"]].apply(pd.to_numeric, errors="coerce")
        if val.empty or test.empty:
            continue
        records.append(
            {
                "model": model,
                "model_type": model_type,
                "folds": int(test.shape[0]),
                "val_mae": float(val["mae"].mean()),
                "val_rmse": float(val["rmse"].mean()),
                "val_r2": float(val["r2"].mean()),
                "test_mae": float(test["mae"].mean()),
                "test_rmse": float(test["rmse"].mean()),
                "test_r2": float(test["r2"].mean()),
                "test_mae_std": float(test["mae"].std(ddof=1)) if len(test) > 1 else 0.0,
                "test_rmse_std": float(test["rmse"].std(ddof=1)) if len(test) > 1 else 0.0,
                "test_r2_std": float(test["r2"].std(ddof=1)) if len(test) > 1 else 0.0,
            }
        )
    summary = pd.DataFrame(records).sort_values(["val_rmse", "test_rmse"], ascending=True)
    best = summary.iloc[0].to_dict()
    return summary, {
        "selection_rule": "single_algorithm_family_by_mean_validation_rmse_across_folds",
        "note": (
            "Fixed model families and fixed blends are selected by validation RMSE only. "
            "Test metrics are reported after selection."
        ),
        "best_by_validation": best,
    }


def fold_train_tertiles(splits_dir: Path, fold: int, target: str) -> tuple[float, float]:
    df = pd.read_csv(splits_dir / f"fold_{fold}.csv")
    fold_col = f"fold_{fold}"
    train = df[df[fold_col].eq("train")]
    groups = train[["group_plot_rep_n", target]].drop_duplicates()
    return float(groups[target].quantile(1.0 / 3.0)), float(groups[target].quantile(2.0 / 3.0))


def map_to_level(values: Iterable[float], low_cut: float, high_cut: float) -> np.ndarray:
    mapped = []
    for value in values:
        if value <= low_cut:
            mapped.append(0)
        elif value <= high_cut:
            mapped.append(1)
        else:
            mapped.append(2)
    return np.asarray(mapped, dtype=int)


def compute_level_metrics(predictions: pd.DataFrame, splits_dir: Path, target: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model, sub in predictions.groupby("model"):
        all_true: list[int] = []
        all_pred: list[int] = []
        for fold, fold_df in sub.groupby("fold"):
            low_cut, high_cut = fold_train_tertiles(splits_dir, int(fold), target)
            all_true.extend(map_to_level(fold_df["y_true"].to_numpy(), low_cut, high_cut).tolist())
            all_pred.extend(map_to_level(fold_df["y_pred"].to_numpy(), low_cut, high_cut).tolist())
        y_true = np.asarray(all_true, dtype=int)
        y_pred = np.asarray(all_pred, dtype=int)
        diff = np.abs(y_true - y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
        recalls = {}
        for i, label in INT_TO_LABEL.items():
            denom = cm[i, :].sum()
            recalls[f"recall_{label}"] = float(cm[i, i] / denom) if denom else math.nan
        rows.append(
            {
                "model": model,
                "n_samples": int(len(y_true)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
                "within_1_accuracy": float(np.mean(diff <= 1)),
                "ordinal_mae_steps": float(np.mean(diff)),
                "quadratic_weighted_kappa": float(
                    cohen_kappa_score(y_true, y_pred, labels=CLASS_LABELS, weights="quadratic")
                ),
                "two_step_error_count": int(np.sum(diff == 2)),
                "confusion_matrix": json.dumps(cm.tolist()),
                **recalls,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["quadratic_weighted_kappa", "accuracy"], ascending=[False, False]
    )


def write_markdown_summary(
    output_dir: Path,
    model_summary: pd.DataFrame,
    selection: dict[str, object],
    level_summary: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    best = selection["best_by_validation"]
    top_models = model_summary.head(12).copy()
    top_levels = level_summary.head(12).copy()

    lines = [
        "# NUtE Booster Experiment Summary",
        "",
        "## Setup",
        "",
        f"- View/plant: `{args.view}/PL{args.plant}`",
        f"- Target: `{args.target}`",
        "- Feature table: current enhanced 701-feature V10/PL1 cache",
        "- Selection rule: mean validation RMSE across the same five folds",
        "",
        "## Best Validation-Selected Model",
        "",
        f"- Model: `{best['model']}` ({best['model_type']})",
        f"- Validation RMSE: {best['val_rmse']:.4f}",
        f"- Test R2: {best['test_r2']:.4f}",
        f"- Test RMSE: {best['test_rmse']:.4f}",
        f"- Test MAE: {best['test_mae']:.4f}",
        "",
        "## Top Regression Models",
        "",
        "| Model | Type | Val RMSE | Test R2 | Test RMSE | Test MAE |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for _, row in top_models.iterrows():
        lines.append(
            "| {model} | {model_type} | {val_rmse:.4f} | {test_r2:.4f} | {test_rmse:.4f} | {test_mae:.4f} |".format(
                **row.to_dict()
            )
        )

    lines.extend(
        [
            "",
            "## Top Regression-to-Tertile Level Results",
            "",
            "| Model | Accuracy | Within-1 | QWK | Macro-F1 | Recall Low | Recall Mid | Recall High |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in top_levels.iterrows():
        lines.append(
            "| {model} | {accuracy:.4f} | {within_1_accuracy:.4f} | {quadratic_weighted_kappa:.4f} | {macro_f1:.4f} | {recall_low:.4f} | {recall_medium:.4f} | {recall_high:.4f} |".format(
                **row.to_dict()
            )
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `baseline_extra_trees_120` mirrors the current NUtE main model family.",
            "- Fixed blends are predefined equal-weight averages, so they can be compared under the same validation rule.",
            "- Output metrics are row-level single-image metrics; grouped plot-level confidence should be interpreted more conservatively.",
            "",
        ]
    )
    (output_dir / "RUN_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def save_final_model_bundle(
    features: pd.DataFrame,
    feature_cols: list[str],
    candidates: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    if not args.save_final_model_dir:
        return {}
    if args.final_model_name not in candidates:
        raise ValueError(
            f"Unknown final model {args.final_model_name!r}. Available: {sorted(candidates)}"
        )

    output_dir = Path(args.save_final_model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_all_view_data(
        features=features,
        feature_cols=feature_cols,
        splits_dir=Path(args.splits_dir),
        view=args.view,
        plant=args.plant,
        target=args.target,
    )
    X = df[feature_cols]
    y = df[args.target].astype(float).to_numpy()
    model = clone(candidates[args.final_model_name])
    print(
        f"\nTraining final {args.final_model_name} on {len(df)} rows "
        f"and {len(feature_cols)} features..."
    )
    model.fit(X, y)
    pred = np.asarray(model.predict(X), dtype=float).ravel()
    metrics = evaluate(y, pred)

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
    train_predictions = df[[col for col in pred_cols if col in df.columns]].copy()
    train_predictions["model"] = args.final_model_name
    train_predictions["y_true"] = y
    train_predictions["y_pred"] = pred
    train_predictions["residual"] = train_predictions["y_pred"] - train_predictions["y_true"]
    train_predictions.to_csv(output_dir / "train_predictions.csv", index=False, encoding="utf-8-sig")

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "target_column": args.target,
        "best_model": args.final_model_name,
        "feature_set": "all",
        "view": args.view,
        "plant": args.plant,
        "note": (
            "Final demo model trained on all selected V10/PL1 samples. "
            "Use fixed-fold outputs for honest accuracy."
        ),
    }
    joblib.dump(bundle, output_dir / "model_bundle.joblib")
    summary = {
        "target_column": args.target,
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "model_name": args.final_model_name,
        "view": args.view,
        "plant": args.plant,
        "training_metrics_sanity_check": metrics,
        "model_bundle": str((output_dir / "model_bundle.joblib").resolve()),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run(args: argparse.Namespace) -> dict[str, object]:
    start = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_csv(args.features_csv)
    features["image_path_key"] = normalize_path_series(features["image_path"])
    feature_cols = [col for col in features.columns if col.startswith("f_")]
    if not feature_cols:
        raise ValueError("No feature columns found.")

    candidates = make_candidates(args.seed, args.quick)
    if args.models.strip():
        requested = [name.strip() for name in args.models.split(",") if name.strip()]
        missing = [name for name in requested if name not in candidates]
        if missing:
            raise ValueError(f"Unknown candidate(s): {missing}. Available: {sorted(candidates)}")
        candidates = {name: candidates[name] for name in requested}

    final_summary = {}
    if args.save_final_model_dir:
        final_summary = save_final_model_bundle(features, feature_cols, candidates, args)
        if args.only_save_final_model:
            return final_summary
    blend_specs = {
        "blend_et_lgb_xgb_equal": [
            "extra_trees_500_sqrt_leaf1",
            "lightgbm_leaves15_l2",
            "xgboost_depth2_l2",
        ],
        "blend_et_lgb_xgb_cat_equal": [
            "extra_trees_500_sqrt_leaf1",
            "lightgbm_leaves15_l2",
            "xgboost_depth2_l2",
            "catboost_depth4_l2",
        ],
        "blend_tree_boosters_equal": [
            "lightgbm_leaves15_l2",
            "lightgbm_depth3_l2",
            "xgboost_depth2_l2",
            "catboost_depth4_l2",
        ],
    }

    rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    splits_dir = Path(args.splits_dir)

    for fold in range(1, args.n_folds + 1):
        fold_start = time.time()
        fold_col = f"fold_{fold}"
        df = load_fold_data(
            features=features,
            feature_cols=feature_cols,
            splits_dir=splits_dir,
            fold=fold,
            view=args.view,
            plant=args.plant,
            target=args.target,
        )
        role = df[fold_col].astype(str)
        idx_by_split = {
            "train": np.flatnonzero(role.eq("train").to_numpy()),
            "val": np.flatnonzero(role.eq("val").to_numpy()),
            "test": np.flatnonzero(role.eq("test").to_numpy()),
        }
        X = df[feature_cols]
        y = df[args.target].astype(float).to_numpy()
        if min(len(v) for v in idx_by_split.values()) == 0:
            raise ValueError(f"Fold {fold} has an empty train/val/test split.")

        print(
            f"\nFold {fold}: rows={len(df)}, train={len(idx_by_split['train'])}, "
            f"val={len(idx_by_split['val'])}, test={len(idx_by_split['test'])}, "
            f"features={len(feature_cols)}"
        )

        pred_store: dict[str, dict[str, np.ndarray]] = {}
        for name, estimator in candidates.items():
            model = clone(estimator)
            print(f"  training {name}...", flush=True)
            model.fit(X.iloc[idx_by_split["train"]], y[idx_by_split["train"]])
            pred_store[name] = {}
            for split_name, indices in idx_by_split.items():
                pred = np.asarray(model.predict(X.iloc[indices]), dtype=float).ravel()
                pred_store[name][split_name] = pred
                metric = evaluate(y[indices], pred)
                rows.append(
                    {
                        "fold": fold,
                        "model": name,
                        "model_type": "fixed_model",
                        "split": split_name,
                        **metric,
                    }
                )
                if split_name == "test":
                    prediction_frames.append(
                        record_prediction_rows(df, indices, fold, name, y[indices], pred)
                    )

        for split_name, indices in idx_by_split.items():
            add_fixed_blends(
                fold=fold,
                split_name=split_name,
                split_indices=indices,
                df=df,
                y_split=y[indices],
                pred_store=pred_store,
                blend_specs=blend_specs,
                rows=rows,
                prediction_frames=prediction_frames,
            )
        print(f"  fold {fold} finished in {time.time() - fold_start:.1f}s")

    metrics = pd.DataFrame(rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    model_summary, selection = summarize_models(metrics)
    level_summary = compute_level_metrics(predictions, splits_dir, args.target)

    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    model_summary.to_csv(output_dir / "five_fold_model_summary.csv", index=False, encoding="utf-8-sig")
    level_summary.to_csv(output_dir / "level_metrics_by_model.csv", index=False, encoding="utf-8-sig")
    (output_dir / "global_validation_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run_summary = {
        "features_csv": str(Path(args.features_csv).resolve()),
        "splits_dir": str(splits_dir.resolve()),
        "output_dir": str(output_dir.resolve()),
        "view": args.view,
        "plant": args.plant,
        "target": args.target,
        "n_folds": args.n_folds,
        "feature_count": len(feature_cols),
        "candidate_count": len(candidates),
        "elapsed_seconds": time.time() - start,
        "best_by_validation": selection["best_by_validation"],
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown_summary(output_dir, model_summary, selection, level_summary, args)

    print("\nTop regression candidates:")
    print(model_summary.head(12).to_string(index=False))
    print("\nTop level candidates:")
    print(
        level_summary[
            [
                "model",
                "accuracy",
                "within_1_accuracy",
                "quadratic_weighted_kappa",
                "macro_f1",
                "recall_low",
                "recall_medium",
                "recall_high",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )
    print(f"\nSaved outputs to: {output_dir}")
    return run_summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
