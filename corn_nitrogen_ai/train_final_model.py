"""Train a final prediction model on all selected samples for the web demo.

This script is for deployment/demo use after validation experiments have chosen
a model family. It intentionally reports in-sample metrics only as a sanity
check; honest performance should come from the fixed train/val/test folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


from .features import extract_features_for_metadata
from .train_ml import (
    FEATURE_SETS,
    _filter_metadata,
    _load_or_build_metadata,
    _make_models,
    select_feature_columns,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", default="outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote")
    parser.add_argument("--metadata-csv", default=None)
    parser.add_argument("--features-csv", default=None)
    parser.add_argument("--view", default="R3")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    parser.add_argument("--model-name", default="hybrid_vote")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    return parser


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata, target_col = _load_or_build_metadata(args, output_dir)
    metadata = _filter_metadata(metadata, args.view, args.plant, limit=0, seed=args.seed)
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
    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    feature_cols = select_feature_columns(all_feature_cols, args.feature_set)

    models = _make_models(args.seed, args.fast, n_features=len(feature_cols))
    if args.model_name not in models:
        raise ValueError(f"Unknown model {args.model_name!r}. Choose from {sorted(models)}")

    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    model = models[args.model_name]
    print(f"Training final model {args.model_name} on {len(df)} rows and {len(feature_cols)} features...")
    model.fit(X, y)
    pred = np.asarray(model.predict(X), dtype=float).ravel()
    metrics = evaluate(y, pred)

    pred_df = df[
        [
            col
            for col in ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant", "variety"]
            if col in df.columns
        ]
    ].copy()
    pred_df["model"] = args.model_name
    pred_df["y_true"] = y
    pred_df["y_pred"] = pred
    pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
    pred_df.to_csv(output_dir / "train_predictions.csv", index=False, encoding="utf-8-sig")

    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "target_column": str(target_col),
        "best_model": args.model_name,
        "feature_set": args.feature_set,
        "view": args.view,
        "plant": args.plant,
        "note": "Final demo model trained on all selected samples; use fold results for honest accuracy.",
    }
    joblib.dump(bundle, output_dir / "model_bundle.joblib")

    summary = {
        "target_column": str(target_col),
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "all_features": int(len(all_feature_cols)),
        "feature_set": args.feature_set,
        "model_name": args.model_name,
        "view": args.view,
        "plant": args.plant,
        "training_metrics_sanity_check": metrics,
        "model_bundle": str(output_dir / "model_bundle.joblib"),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
