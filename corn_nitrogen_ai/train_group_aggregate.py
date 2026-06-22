"""Train a group-level model using aggregated features from multiple images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


from .features import extract_features_for_metadata
from .metadata import build_metadata
from .train_ml import FEATURE_SETS, select_feature_columns


DEFAULT_VIEWS = ["R1", "R3", "V5", "V10"]
DEFAULT_PLANTS = ["1", "2"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", default="outputs/group_aggregate/leaf_nitrogen_concentration_all_views")
    parser.add_argument("--feature-cache-dir", default="outputs/group_aggregate/_feature_cache")
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS)
    parser.add_argument("--plants", nargs="+", default=DEFAULT_PLANTS)
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    parser.add_argument("--split-csv", default="outputs/splits/leaf_nitrogen_concentration_75_15_10/fold_1.csv")
    parser.add_argument("--fold-id", default="fold_1")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def slugify(value: object) -> str:
    text = str(value).strip().lower()
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_")


def filter_metadata(metadata: pd.DataFrame, view: str, plant: str) -> pd.DataFrame:
    out = metadata.copy()
    out = out[out["view"].astype(str).str.upper() == view.upper()]
    out = out[out["plant"].astype(str) == str(plant)]
    return out.reset_index(drop=True)


def load_features_for_slice(
    metadata: pd.DataFrame,
    view: str,
    plant: str,
    feature_set: str,
    cache_dir: Path,
    force: bool,
) -> pd.DataFrame:
    slice_df = filter_metadata(metadata, view, plant)
    if slice_df.empty:
        return pd.DataFrame()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"features__view_{slugify(view)}__plant_{slugify(plant)}.csv"
    features = extract_features_for_metadata(slice_df, cache_path, force=force)
    df = slice_df.merge(features, on="image_path", how="inner")

    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    feature_cols = select_feature_columns(all_feature_cols, feature_set)
    base_cols = ["group_plot_rep_n", "target", "plot_id", "rep", "nitrogen", "variety"]
    keep_cols = [col for col in base_cols if col in df.columns] + feature_cols
    df = df[keep_cols].copy()

    prefix = f"{view.upper()}_PL{plant}"
    grouped = df.groupby("group_plot_rep_n", dropna=False)
    agg = grouped[feature_cols].mean().reset_index()
    agg = agg.rename(columns={col: f"{prefix}__{col}" for col in feature_cols})
    meta = grouped[[col for col in base_cols if col in df.columns and col != "group_plot_rep_n"]].first().reset_index()
    return meta.merge(agg, on="group_plot_rep_n", how="inner")


def build_group_table(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    metadata, target_col = build_metadata(args.image_root, args.phenotype_file, args.target)
    cache_dir = Path(args.feature_cache_dir)

    parts = []
    base_cols = ["group_plot_rep_n", "target", "plot_id", "rep", "nitrogen", "variety"]
    base = (
        metadata[[col for col in base_cols if col in metadata.columns]]
        .groupby("group_plot_rep_n", dropna=False)
        .first()
        .reset_index()
    )
    for view in args.views:
        for plant in args.plants:
            part = load_features_for_slice(
                metadata,
                view,
                plant,
                args.feature_set,
                cache_dir,
                args.force_features,
            )
            if part.empty:
                continue
            feature_cols = [col for col in part.columns if "__f_" in col]
            parts.append(part[["group_plot_rep_n", *feature_cols]])

    if not parts:
        raise ValueError("No aggregate features could be built.")

    table = base.copy()
    for part in parts:
        table = table.merge(part, on="group_plot_rep_n", how="left")
    table = table.dropna(subset=["target"]).reset_index(drop=True)
    return table, target_col


def indices_from_split_file(df: pd.DataFrame, split_csv: str | Path, fold_id: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_df = pd.read_csv(split_csv)
    required = {"group_plot_rep_n", fold_id}
    missing = required.difference(split_df.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")
    group_split = (
        split_df[["group_plot_rep_n", fold_id]]
        .drop_duplicates()
        .rename(columns={fold_id: "_split"})
    )
    split_counts = group_split.groupby("group_plot_rep_n")["_split"].nunique()
    leaking = split_counts[split_counts > 1]
    if not leaking.empty:
        raise ValueError(f"Split CSV has leaking groups: {leaking.index.astype(str).tolist()[:10]}")

    merged = df.merge(group_split, on="group_plot_rep_n", how="left", validate="one_to_one")
    if merged["_split"].isna().any():
        raise ValueError(f"{int(merged['_split'].isna().sum())} groups are missing split labels.")
    train_idx = merged.index[merged["_split"] == "train"].to_numpy()
    val_idx = merged.index[merged["_split"] == "val"].to_numpy()
    test_idx = merged.index[merged["_split"] == "test"].to_numpy()
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError("Train/val/test must all be non-empty.")
    return train_idx, val_idx, test_idx


def make_models(seed: int, fast: bool) -> dict[str, object]:
    tree_count = 160 if fast else 400
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0, random_state=seed)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
    }


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_predictions(predictions: pd.DataFrame, output_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.scatter(predictions["y_true"], predictions["y_pred"], s=24, alpha=0.75)
    lo = min(float(predictions["y_true"].min()), float(predictions["y_pred"].min()))
    hi = max(float(predictions["y_true"].max()), float(predictions["y_pred"].max()))
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("Measured leaf nitrogen concentration")
    plt.ylabel("Predicted leaf nitrogen concentration")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, target_col = build_group_table(args)
    df.to_csv(output_dir / "group_features.csv", index=False, encoding="utf-8-sig")

    feature_cols = [col for col in df.columns if "__f_" in col]
    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    train_idx, val_idx, test_idx = indices_from_split_file(df, args.split_csv, args.fold_id)

    metrics_rows = []
    predictions_by_model = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None
    for name, model in make_models(args.seed, args.fast).items():
        print(f"Training {name}...")
        model.fit(X.iloc[train_idx], y[train_idx])
        pred_train = model.predict(X.iloc[train_idx])
        pred_val = model.predict(X.iloc[val_idx])
        pred_test = model.predict(X.iloc[test_idx])
        train_metrics = evaluate(y[train_idx], pred_train)
        val_metrics = evaluate(y[val_idx], pred_val)
        test_metrics = evaluate(y[test_idx], pred_test)
        metrics_rows.extend(
            [
                {"model": name, "split": "train", **train_metrics},
                {"model": name, "split": "val", **val_metrics},
                {"model": name, "split": "test", **test_metrics},
            ]
        )
        pred_df = df.iloc[test_idx][
            ["group_plot_rep_n", "plot_id", "rep", "nitrogen", "variety"]
            if "variety" in df.columns
            else ["group_plot_rep_n", "plot_id", "rep", "nitrogen"]
        ].copy()
        pred_df["model"] = name
        pred_df["y_true"] = y[test_idx]
        pred_df["y_pred"] = pred_test
        pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
        predictions_by_model[name] = pred_df

        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            best_name = name
            best_model = model

    if best_model is None or best_name is None:
        raise RuntimeError("No model trained.")

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions = pd.concat(predictions_by_model.values(), ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    joblib.dump(
        {
            "model": best_model,
            "feature_cols": feature_cols,
            "target_column": str(target_col),
            "best_model": best_name,
            "views": args.views,
            "plants": args.plants,
        },
        output_dir / "group_model_bundle.joblib",
    )
    best_predictions = predictions_by_model[best_name]
    plot_predictions(best_predictions, output_dir / "pred_vs_true.png", f"Group aggregate: {best_name}")
    best_test = metrics[(metrics["model"] == best_name) & (metrics["split"] == "test")].iloc[0].to_dict()
    summary = {
        "target_column": str(target_col),
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "feature_set": args.feature_set,
        "views": args.views,
        "plants": args.plants,
        "split_csv": str(args.split_csv),
        "fold_id": args.fold_id,
        "best_model": best_name,
        "best_val_rmse": float(best_rmse),
        "best_test_rmse": float(best_test["rmse"]),
        "best_test_mae": float(best_test["mae"]),
        "best_test_r2": float(best_test["r2"]),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(metrics[metrics["split"] == "test"].sort_values("rmse").to_string(index=False))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
