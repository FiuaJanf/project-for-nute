"""Build a model bundle by averaging selected models from fold outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from .train_ml import MeanEnsembleRegressor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fold-root",
        default="outputs/optimization/calibration_candidate/view_r3__plant_1__feature_all",
        help="Directory containing fold_N/model_bundle.joblib files.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/final_models/leaf_nitrogen_r3_pl1_calibrated_fold_ensemble",
    )
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument(
        "--model-name",
        default="calibrated_fold_ensemble",
        help="Name stored in the output bundle.",
    )
    return parser


def run(args: argparse.Namespace) -> dict[str, object]:
    """Load selected fold bundles and save a mean-ensemble model bundle."""
    fold_root = Path(args.fold_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    models = []
    component_names = []
    feature_cols: list[str] | None = None
    target_column = "target"
    feature_set = "features"

    for fold in range(1, args.n_folds + 1):
        bundle_path = fold_root / f"fold_{fold}" / "model_bundle.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing fold model bundle: {bundle_path}")
        bundle = joblib.load(bundle_path)
        current_features = list(bundle["feature_cols"])
        if feature_cols is None:
            feature_cols = current_features
        elif current_features != feature_cols:
            raise ValueError(f"Feature columns differ in {bundle_path}")
        models.append(bundle["model"])
        component_names.append(str(bundle.get("best_model", f"fold_{fold}")))
        target_column = str(bundle.get("target_column", target_column))
        feature_set = str(bundle.get("feature_set", feature_set))

    if feature_cols is None:
        raise RuntimeError("No fold models were loaded.")

    ensemble = MeanEnsembleRegressor(models)
    output_bundle = {
        "model": ensemble,
        "feature_cols": feature_cols,
        "target_column": target_column,
        "best_model": args.model_name,
        "feature_set": feature_set,
        "component_models": component_names,
        "source_fold_root": str(fold_root),
    }
    bundle_path = output_dir / "model_bundle.joblib"
    joblib.dump(output_bundle, bundle_path)

    info = {
        "model": args.model_name,
        "target_column": target_column,
        "feature_set": feature_set,
        "feature_count": len(feature_cols),
        "component_models": component_names,
        "source_fold_root": str(fold_root),
        "bundle": str(bundle_path),
    }
    (output_dir / "model_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return info


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
