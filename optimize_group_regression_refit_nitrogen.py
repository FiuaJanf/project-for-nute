"""Refit-after-validation group-level regression optimization.

This script brings the continuous nitrogen-trait regression branch up to the
same feature path used by the latest group-level classification work:

- cached all-view/all-plant group features
- cross-view aggregate and delta features
- enhanced R3/PL1 hand features
- optional U-Net mask features

Model choice is made on validation RMSE. The selected candidate is then refit
on train+validation and evaluated on the fixed held-out test groups.
Use --target to switch the phenotype column, for example NUtE or TotalN.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from corn_nitrogen_ai.train_ml import MeanEnsembleRegressor, WeightedEnsembleRegressor
from corn_nitrogen_ai.metadata import build_metadata
from optimize_group_ensemble_nitrogen_levels import (
    DEFAULT_ENHANCED_FEATURES,
    DEFAULT_GROUP_FEATURES,
    DEFAULT_SPLIT_META,
    DEFAULT_SPLITS_DIR,
    build_enriched_group_features,
)


DEFAULT_OUTPUT_DIR = "outputs/regression/group_refit_enriched_unet_t052"


@dataclass(frozen=True)
class RegressorSpec:
    name: str
    kind: str
    k: int
    extra: tuple[tuple[str, object], ...] = ()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features", default=DEFAULT_GROUP_FEATURES)
    parser.add_argument("--enhanced-features", default=DEFAULT_ENHANCED_FEATURES)
    parser.add_argument("--split-meta", default=DEFAULT_SPLIT_META)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument(
        "--target",
        default="Leaf nitrogen concentration",
        help="Phenotype column to predict, for example NUtE, TotalN, or Leaf nitrogen concentration.",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--unet-features",
        default="outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features.csv",
        help="Optional U-Net feature CSV. Pass none/null/false/off to disable.",
    )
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
    parser.add_argument(
        "--feature-groups",
        default="all",
        help="Comma-separated feature groups from build_enriched_group_features.",
    )
    parser.add_argument(
        "--k-values",
        default="80,160,320,600,1000",
        help="Comma-separated SelectKBest feature counts for linear/tree members.",
    )
    parser.add_argument(
        "--svr-k-values",
        default="160,320",
        help="Comma-separated SelectKBest feature counts for optional SVR members.",
    )
    parser.add_argument(
        "--include-svr",
        action="store_true",
        help="Include SVR candidates. They are slower and off by default.",
    )
    parser.add_argument("--tree-estimators", type=int, default=180)
    return parser


def parse_int_list(values: str, default: list[int]) -> list[int]:
    if not values:
        return default
    return [int(item.strip()) for item in values.split(",") if item.strip()]


def candidate_specs(args: argparse.Namespace) -> list[RegressorSpec]:
    k_values = parse_int_list(args.k_values, [80, 160, 320, 600, 1000])
    specs: list[RegressorSpec] = []
    for k in k_values:
        specs.extend(
            [
                RegressorSpec(f"ridgecv_f{k}", "ridgecv", k),
                RegressorSpec(f"bayesian_f{k}", "bayesian", k),
                RegressorSpec(f"extra_trees_f{k}", "extra_trees", k),
                RegressorSpec(f"random_forest_f{k}", "random_forest", k),
                RegressorSpec(f"gradient_boosting_f{k}", "gradient_boosting", k),
                RegressorSpec(f"hist_gradient_boosting_f{k}", "hist_gradient_boosting", k),
            ]
        )
    if args.include_svr:
        for k in parse_int_list(args.svr_k_values, [160, 320]):
            specs.extend(
                [
                    RegressorSpec(f"svr_c1_f{k}", "svr", k, (("C", 1.0),)),
                    RegressorSpec(f"svr_c3_f{k}", "svr", k, (("C", 3.0),)),
                ]
            )
    return specs


def build_regressor(spec: RegressorSpec, n_features: int, seed: int, args: argparse.Namespace) -> Pipeline:
    k = max(1, min(int(spec.k), int(n_features)))
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
        ("select", SelectKBest(score_func=f_regression, k=k)),
    ]
    if spec.kind in {"ridgecv", "bayesian", "svr"}:
        steps.append(("scaler", StandardScaler()))

    if spec.kind == "ridgecv":
        model = RidgeCV(alphas=np.logspace(-3, 3, 25))
    elif spec.kind == "bayesian":
        model = BayesianRidge()
    elif spec.kind == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=args.tree_estimators,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        )
    elif spec.kind == "random_forest":
        model = RandomForestRegressor(
            n_estimators=args.tree_estimators,
            random_state=seed,
            n_jobs=1,
            max_features="sqrt",
            min_samples_leaf=2,
        )
    elif spec.kind == "gradient_boosting":
        model = GradientBoostingRegressor(
            n_estimators=max(100, args.tree_estimators),
            learning_rate=0.035,
            max_depth=2,
            min_samples_leaf=4,
            subsample=0.85,
            random_state=seed,
        )
    elif spec.kind == "hist_gradient_boosting":
        model = HistGradientBoostingRegressor(
            max_iter=max(100, args.tree_estimators),
            learning_rate=0.035,
            l2_regularization=0.1,
            max_leaf_nodes=15,
            min_samples_leaf=8,
            random_state=seed,
        )
    elif spec.kind == "svr":
        extra = dict(spec.extra)
        model = SVR(C=float(extra.get("C", 1.0)), epsilon=0.05, gamma="scale")
    else:
        raise ValueError(f"Unknown regressor kind: {spec.kind}")

    steps.append(("model", model))
    return Pipeline(steps)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def fit_predict(
    model: object,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_target: pd.DataFrame,
) -> np.ndarray:
    fitted = clone(model)
    fitted.fit(X_train, y_train)
    return np.asarray(fitted.predict(X_target), dtype=float).ravel()


def ensemble_candidate_rows(
    val_predictions: dict[str, np.ndarray],
    val_rmse: dict[str, float],
    test_predictions: dict[str, np.ndarray],
    y_val: np.ndarray,
    y_test: np.ndarray,
    fold: int,
) -> tuple[list[dict[str, object]], dict[str, np.ndarray]]:
    rows: list[dict[str, object]] = []
    candidate_test_predictions: dict[str, np.ndarray] = {}
    ranked = sorted(val_rmse.items(), key=lambda item: item[1])

    for name in val_predictions:
        val_pred = val_predictions[name]
        test_pred = test_predictions[name]
        candidate_test_predictions[name] = test_pred
        rows.append(
            {
                "fold": fold,
                "model": name,
                "candidate_type": "single",
                **{f"val_{k}": v for k, v in evaluate(y_val, val_pred).items()},
                **{f"test_{k}": v for k, v in evaluate(y_test, test_pred).items()},
            }
        )

    for top_n in [3, 5, 7, 9]:
        selected = [name for name, _ in ranked[:top_n]]
        if len(selected) < top_n:
            continue
        val_stack = np.vstack([val_predictions[name] for name in selected])
        test_stack = np.vstack([test_predictions[name] for name in selected])
        mean_val = val_stack.mean(axis=0)
        mean_test = test_stack.mean(axis=0)
        mean_name = f"val_top{top_n}_mean"
        candidate_test_predictions[mean_name] = mean_test
        rows.append(
            {
                "fold": fold,
                "model": mean_name,
                "candidate_type": "ensemble",
                "members": ";".join(selected),
                **{f"val_{k}": v for k, v in evaluate(y_val, mean_val).items()},
                **{f"test_{k}": v for k, v in evaluate(y_test, mean_test).items()},
            }
        )

        weights = np.asarray([1.0 / max(val_rmse[name], 1e-9) for name in selected], dtype=float)
        weights = weights / weights.sum()
        weighted_val = np.tensordot(weights, val_stack, axes=(0, 0))
        weighted_test = np.tensordot(weights, test_stack, axes=(0, 0))
        weighted_name = f"val_top{top_n}_invval_weight"
        candidate_test_predictions[weighted_name] = weighted_test
        rows.append(
            {
                "fold": fold,
                "model": weighted_name,
                "candidate_type": "ensemble",
                "members": ";".join(selected),
                **{f"val_{k}": v for k, v in evaluate(y_val, weighted_val).items()},
                **{f"test_{k}": v for k, v in evaluate(y_test, weighted_test).items()},
            }
        )

    return rows, candidate_test_predictions


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    specs: list[RegressorSpec],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_val, y_val = X.iloc[val_idx], y[val_idx]
    X_fit, y_fit = X.iloc[fit_idx], y[fit_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    val_predictions: dict[str, np.ndarray] = {}
    val_rmse: dict[str, float] = {}
    refit_test_predictions: dict[str, np.ndarray] = {}

    for idx, spec in enumerate(specs):
        model = build_regressor(spec, len(feature_cols), args.seed + fold * 1000 + idx, args)
        print(f"  fold {fold}: {spec.name}", flush=True)
        pred_val = fit_predict(model, X_train, y_train, X_val)
        val_predictions[spec.name] = pred_val
        val_rmse[spec.name] = evaluate(y_val, pred_val)["rmse"]
        pred_test = fit_predict(model, X_fit, y_fit, X_test)
        refit_test_predictions[spec.name] = pred_test

    rows, candidate_test_predictions = ensemble_candidate_rows(
        val_predictions,
        val_rmse,
        refit_test_predictions,
        y_val,
        y_test,
        fold,
    )

    prediction_rows: list[dict[str, object]] = []
    meta_cols = [
        col
        for col in ["group_plot_rep_n", "plot_id", "rep", "nitrogen", "variety"]
        if col in df.columns
    ]
    test_meta = df.iloc[test_idx][meta_cols].reset_index(drop=True)
    for name, pred_test in candidate_test_predictions.items():
        pred_df = test_meta.copy()
        pred_df["fold"] = fold
        pred_df["model"] = name
        pred_df["y_true"] = y_test
        pred_df["y_pred"] = pred_test
        pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
        prediction_rows.extend(pred_df.to_dict("records"))

    return rows, prediction_rows


def summarize(fold_rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(fold_rows)
    means = (
        df.groupby("model", as_index=False)[
            ["val_mae", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2"]
        ]
        .mean()
    )
    stds = (
        df.groupby("model", as_index=False)[["test_mae", "test_rmse", "test_r2"]]
        .std()
        .rename(
            columns={
                "test_mae": "test_mae_std",
                "test_rmse": "test_rmse_std",
                "test_r2": "test_r2_std",
            }
        )
    )
    meta = df.groupby("model", as_index=False).agg(
        candidate_type=("candidate_type", "first"),
        members=("members", "first"),
    )
    result = means.merge(stds, on="model", how="left").merge(meta, on="model", how="left")
    for col in ["test_mae_std", "test_rmse_std", "test_r2_std"]:
        result[col] = result[col].fillna(0.0)
    return result.sort_values(["val_rmse", "test_rmse"], ascending=True)


def replace_group_target(
    df: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, str]:
    """Replace the cached group-feature target with the requested phenotype target."""
    target_name = str(getattr(args, "target", "") or "Leaf nitrogen concentration")
    metadata, target_col = build_metadata(
        getattr(args, "image_root", "image"),
        getattr(args, "phenotype_file", None),
        target_name,
    )
    group_target = (
        metadata[["group_plot_rep_n", "target"]]
        .dropna(subset=["target"])
        .groupby("group_plot_rep_n", as_index=False)
        .first()
        .rename(columns={"target": "_requested_target"})
    )
    out = df.drop(columns=["target"], errors="ignore").merge(
        group_target,
        on="group_plot_rep_n",
        how="left",
        validate="one_to_one",
    )
    missing = int(out["_requested_target"].isna().sum())
    if missing:
        raise ValueError(f"{missing} groups are missing requested target {target_col!r}.")
    out = out.rename(columns={"_requested_target": "target"})
    return out.dropna(subset=["target"]).reset_index(drop=True), str(target_col)


def fit_final_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    specs: list[RegressorSpec],
    summary: pd.DataFrame,
    best_row: dict[str, object],
    args: argparse.Namespace,
    target_column: str,
) -> dict[str, object]:
    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    model_name = str(best_row["model"])
    spec_by_name = {spec.name: spec for spec in specs}

    if model_name in spec_by_name:
        spec = spec_by_name[model_name]
        model = build_regressor(spec, len(feature_cols), args.seed + 50000, args)
        model.fit(X, y)
        final_model = model
        members = [model_name]
        weights: list[float] | None = None
    else:
        members_text = str(best_row.get("members", ""))
        members = [name for name in members_text.split(";") if name]
        models = []
        for idx, member in enumerate(members):
            spec = spec_by_name[member]
            model = build_regressor(spec, len(feature_cols), args.seed + 50000 + idx, args)
            model.fit(X, y)
            models.append(model)
        if model_name.endswith("_invval_weight"):
            member_val_rmse = {
                str(row["model"]): float(row["val_rmse"])
                for row in summary[["model", "val_rmse"]].to_dict("records")
            }
            raw_weights = [1.0 / max(member_val_rmse[name], 1e-9) for name in members]
            final_model = WeightedEnsembleRegressor(models, raw_weights)
            weights = [float(value) for value in final_model.weights]
        else:
            final_model = MeanEnsembleRegressor(models)
            weights = None

    return {
        "model": final_model,
        "feature_cols": feature_cols,
        "target_column": target_column,
        "best_model": model_name,
        "component_models": members,
        "component_weights": weights,
        "model_scope": "group_level_multi_image_regression",
        "input_note": "Requires group-level features from multiple views/plants; not a single-image upload model.",
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.unet_features or str(args.unet_features).strip().lower() in {"none", "null", "false", "off"}:
        args.unet_features = None

    df, feature_cols = build_enriched_group_features(args)
    df, target_column = replace_group_target(df, args)
    print(f"Target column: {target_column}", flush=True)
    df.to_csv(output_dir / "enriched_group_regression_features.csv", index=False, encoding="utf-8-sig")
    specs = candidate_specs(args)

    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for fold in range(1, args.n_folds + 1):
        print(f"Evaluating regression fold {fold}/{args.n_folds} ...", flush=True)
        rows, preds = evaluate_fold(df, feature_cols, specs, fold, args)
        fold_rows.extend(rows)
        prediction_rows.extend(preds)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows).reset_index(drop=True)
    predictions = pd.DataFrame(prediction_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "regression_summary.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    best_by_validation = summary.iloc[0].to_dict()
    best_observed_test = summary.sort_values("test_rmse", ascending=True).iloc[0].to_dict()
    bundle = fit_final_model(df, feature_cols, specs, summary, best_by_validation, args, target_column)
    bundle_path = output_dir / "final_group_regression_bundle.joblib"
    joblib.dump(bundle, bundle_path)

    result = {
        "target_column": target_column,
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "candidate_count": int(len(specs)),
        "feature_groups": str(args.feature_groups),
        "unet_features": str(args.unet_features) if args.unet_features else None,
        "unet_feature_mode": str(args.unet_feature_mode),
        "unet_merge_mode": str(args.unet_merge_mode),
        "best_by_validation": best_by_validation,
        "best_observed_test": best_observed_test,
        "strict_selection_note": "Use best_by_validation for the fair number. It selects by mean validation RMSE across folds; each fold refits selected candidates on train+validation before test.",
        "best_observed_note": "best_observed_test is exploratory and should not be the main report number.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "summary_csv": str(output_dir / "regression_summary.csv"),
        "predictions_csv": str(output_dir / "predictions.csv"),
        "feature_csv": str(output_dir / "enriched_group_regression_features.csv"),
        "model_bundle": str(bundle_path),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nGroup regression summary:")
    print(
        summary[["model", "candidate_type", "val_rmse", "test_mae", "test_rmse", "test_r2"]]
        .head(20)
        .round(4)
        .to_string(index=False)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
