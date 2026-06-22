"""Predict nitrogen target for one or more images with a trained ML bundle."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib

from .features import extract_image_features


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-bundle", default="outputs/baseline/model_bundle.joblib")
    parser.add_argument("images", nargs="+", help="Image path(s) to predict.")
    return parser


def run(args: argparse.Namespace) -> pd.DataFrame:
    bundle_path = Path(args.model_bundle)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    target_column = bundle.get("target_column", "target")

    rows = []
    for image_path in args.images:
        features = extract_image_features(image_path)
        X = pd.DataFrame([features])
        for col in feature_cols:
            if col not in X.columns:
                X[col] = pd.NA
        pred = float(model.predict(X[feature_cols])[0])
        rows.append(
            {
                "image_path": image_path,
                "predicted_target": pred,
                "target_column": target_column,
            }
        )
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    return result


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
