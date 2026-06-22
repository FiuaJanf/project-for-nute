"""Evaluate pretrained ResNet18 features for true nitrogen level classification.

This script uses cached torchvision ResNet18 ImageNet weights and compares:

1. CNN-only 512-dimensional features.
2. Enhanced hand-crafted features only.
3. Concatenated hand-crafted + CNN features.

The evaluation follows the existing fixed 75/15/10 five-fold split and derives
low/medium/high labels from each training fold's measured leaf nitrogen tertiles.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("TORCH_HOME", str(Path.cwd() / "_torch_cache"))

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from corn_nitrogen_ai.train_cnn import read_rgb_array
from corn_nitrogen_ai.train_ml import _indices_from_split_file, select_feature_columns
from nitrogen_level_classifier import (
    CLASS_NAMES,
    MultiResolutionSubspaceEnsemble,
    concentration_to_level,
    load_dataset,
    thresholds_from_train,
)


DEFAULT_HAND_FEATURES = (
    "outputs/nitrogen_level_classifier/enhanced_optimization/enhanced_features.csv"
)
DEFAULT_SPLITS = "outputs/splits/leaf_nitrogen_concentration_75_15_10"
DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/resnet18_features"


class ImagePathDataset(Dataset):
    def __init__(self, image_paths: list[str], image_mode: str, transform) -> None:
        self.image_paths = image_paths
        self.image_mode = image_mode
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        rgb = read_rgb_array(self.image_paths[idx], self.image_mode)
        image = Image.fromarray(rgb)
        return self.transform(image), idx


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--features-csv", default=DEFAULT_HAND_FEATURES)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--view", default="R3")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--force-cnn-features", action="store_true")
    parser.add_argument(
        "--image-modes",
        nargs="+",
        default=["raw", "masked", "crop"],
        choices=["raw", "masked", "crop"],
    )
    return parser


def load_level_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], str]:
    level_args = argparse.Namespace(
        image_root=args.image_root,
        phenotype_file=args.phenotype_file,
        target=args.target,
        features_csv=args.features_csv,
        feature_set="all",
        view=args.view,
        plant=args.plant,
        seed=args.seed,
        force_features=False,
        label_mode="quantile",
    )
    return load_dataset(level_args)


def make_feature_extractor() -> tuple[nn.Module, transforms.Compose, torch.device]:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    extractor = nn.Sequential(*list(model.children())[:-1])
    extractor.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor.to(device)
    transform = weights.transforms()
    return extractor, transform, device


def extract_resnet_features(
    df: pd.DataFrame,
    image_mode: str,
    output_csv: Path,
    batch_size: int,
    force: bool,
) -> pd.DataFrame:
    if output_csv.exists() and not force:
        return pd.read_csv(output_csv)

    extractor, transform, device = make_feature_extractor()
    dataset = ImagePathDataset(df["image_path"].astype(str).tolist(), image_mode, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    features = np.zeros((len(df), 512), dtype=np.float32)
    with torch.no_grad():
        for batch_images, batch_indices in loader:
            batch_images = batch_images.to(device)
            batch_features = extractor(batch_images).flatten(1).cpu().numpy()
            features[np.asarray(batch_indices, dtype=int)] = batch_features
            done = int(np.max(np.asarray(batch_indices)) + 1)
            if done == len(df) or done % (batch_size * 10) == 0:
                print(f"{image_mode}: extracted {done}/{len(df)}")

    output = pd.DataFrame(features, columns=[f"cnn_resnet18_{image_mode}_{i:03d}" for i in range(512)])
    output.insert(0, "image_path", df["image_path"].astype(str).to_numpy())
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return output


def make_classifier(kind: str, k: int, n_features: int, seed: int) -> Pipeline:
    k = max(1, min(k, n_features))
    if kind == "svc":
        model = CalibratedClassifierCV(
            SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=seed),
            cv=3,
            method="isotonic",
        )
    elif kind == "logistic":
        model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000, random_state=seed)
    else:
        raise ValueError(f"Unknown classifier kind: {kind}")

    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def evaluate_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def evaluate_matrix(
    df: pd.DataFrame,
    X: np.ndarray,
    y_reg: np.ndarray,
    args: argparse.Namespace,
    matrix_name: str,
    classifier_kind: str,
    k_values: list[int],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    label_args = argparse.Namespace(label_mode="quantile")

    for k in k_values:
        for fold in range(1, 6):
            split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
            train_idx, _val_idx, test_idx = _indices_from_split_file(df, split_csv, f"fold_{fold}")
            thresholds = thresholds_from_train(y_reg[train_idx], label_args)
            y_train = concentration_to_level(y_reg[train_idx], *thresholds)
            y_test = concentration_to_level(y_reg[test_idx], *thresholds)

            classifier = make_classifier(classifier_kind, k, X.shape[1], args.seed + fold * 100)
            classifier.fit(X[train_idx], y_train)
            pred_test = classifier.predict(X[test_idx])
            metrics = evaluate_labels(y_test, pred_test)
            rows.append(
                {
                    "matrix": matrix_name,
                    "classifier": classifier_kind,
                    "k": int(k),
                    "fold": fold,
                    "features": int(X.shape[1]),
                    **metrics,
                }
            )
    return rows


def summarize(rows: list[dict[str, object]]) -> pd.DataFrame:
    result = pd.DataFrame(rows)
    return (
        result.groupby(["matrix", "classifier", "k", "features"])
        [["accuracy", "balanced_accuracy", "macro_f1"]]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(("macro_f1", "mean"), ascending=False)
    )


def build_final_hand_model(df: pd.DataFrame, hand_feature_cols: list[str], output_dir: Path, args: argparse.Namespace) -> None:
    """Package the best non-CNN model in the existing demo-compatible format."""
    rng = np.random.default_rng(args.seed)
    label_args = argparse.Namespace(label_mode="quantile")
    y_reg = df["target"].astype(float).to_numpy()
    thresholds = thresholds_from_train(y_reg, label_args)
    y_final = concentration_to_level(y_reg, *thresholds)

    entries: list[dict[str, object]] = []
    for k in [40, 80, 120, 200]:
        k = min(k, len(hand_feature_cols))
        selector = SelectKBest(score_func=f_classif, k=k)
        selector.fit(df[hand_feature_cols], y_final)
        selected_cols = [col for col, keep in zip(hand_feature_cols, selector.get_support()) if keep]
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    CalibratedClassifierCV(
                        SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=args.seed),
                        cv=5,
                        method="isotonic",
                    ),
                ),
            ]
        )
        model.fit(df[selected_cols], y_final)
        entries.append({"name": f"f_classif_{k}", "feature_cols": selected_cols, "model": model})

    for member_idx in range(3):
        selected_cols = rng.choice(hand_feature_cols, size=min(60, len(hand_feature_cols)), replace=False).tolist()
        model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    CalibratedClassifierCV(
                        SVC(C=1.0, gamma="scale", class_weight="balanced", random_state=args.seed + member_idx),
                        cv=5,
                        method="isotonic",
                    ),
                ),
            ]
        )
        model.fit(df[selected_cols], y_final)
        entries.append({"name": f"random_subspace_{member_idx + 1}", "feature_cols": selected_cols, "model": model})

    bundle = {
        "model": MultiResolutionSubspaceEnsemble(entries),
        "feature_cols": hand_feature_cols,
        "target_column": "Leaf nitrogen concentration",
        "label_mode": "quantile",
        "class_names": CLASS_NAMES,
        "thresholds": thresholds,
        "best_model": "multi_resolution_subspace_calibrated_svc",
        "feature_set": "enhanced_all",
        "n_members": len(entries),
        "selection_note": "Demo-compatible final model from enhanced hand-crafted features.",
    }
    joblib.dump(bundle, output_dir / "final_hand_model_bundle.joblib")


def run(args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, hand_feature_cols, target_col = load_level_dataset(args)
    y_reg = df["target"].astype(float).to_numpy()
    hand_X = df[hand_feature_cols].to_numpy(dtype=np.float32)

    all_rows: list[dict[str, object]] = []
    all_rows.extend(
        evaluate_matrix(
            df,
            hand_X,
            y_reg,
            args,
            matrix_name="hand_enhanced",
            classifier_kind="svc",
            k_values=[40, 80, 120, 200],
        )
    )

    for image_mode in args.image_modes:
        cnn_csv = output_dir / f"resnet18_{image_mode}_features.csv"
        cnn_df = extract_resnet_features(
            df,
            image_mode=image_mode,
            output_csv=cnn_csv,
            batch_size=args.batch_size,
            force=args.force_cnn_features,
        )
        cnn_cols = [col for col in cnn_df.columns if col.startswith("cnn_resnet18_")]
        cnn_X = cnn_df[cnn_cols].to_numpy(dtype=np.float32)
        combined_X = np.hstack([hand_X, cnn_X]).astype(np.float32)

        all_rows.extend(
            evaluate_matrix(
                df,
                cnn_X,
                y_reg,
                args,
                matrix_name=f"cnn_{image_mode}",
                classifier_kind="svc",
                k_values=[40, 80, 120, 200, 512],
            )
        )
        all_rows.extend(
            evaluate_matrix(
                df,
                combined_X,
                y_reg,
                args,
                matrix_name=f"hand_plus_cnn_{image_mode}",
                classifier_kind="svc",
                k_values=[80, 120, 200, 300, 500],
            )
        )
        all_rows.extend(
            evaluate_matrix(
                df,
                combined_X,
                y_reg,
                args,
                matrix_name=f"hand_plus_cnn_{image_mode}",
                classifier_kind="logistic",
                k_values=[120, 300, 500],
            )
        )

    result = pd.DataFrame(all_rows)
    summary = summarize(all_rows)
    result.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")

    build_final_hand_model(df, hand_feature_cols, output_dir, args)

    best = summary.iloc[0]
    run_summary = {
        "target_column": target_col,
        "rows": int(len(df)),
        "hand_features": int(len(hand_feature_cols)),
        "best": {
            "matrix": str(best[("matrix", "")]),
            "classifier": str(best[("classifier", "")]),
            "k": int(best[("k", "")]),
            "features": int(best[("features", "")]),
            "accuracy_mean": float(best[("accuracy", "mean")]),
            "balanced_accuracy_mean": float(best[("balanced_accuracy", "mean")]),
            "macro_f1_mean": float(best[("macro_f1", "mean")]),
            "macro_f1_std": float(best[("macro_f1", "std")]),
        },
        "summary_csv": str(output_dir / "summary.csv"),
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "final_hand_model_bundle": str(output_dir / "final_hand_model_bundle.joblib"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nTop results:")
    print(
        summary.head(15)[
            [
                ("matrix", ""),
                ("classifier", ""),
                ("k", ""),
                ("features", ""),
                ("accuracy", "mean"),
                ("macro_f1", "mean"),
                ("macro_f1", "std"),
            ]
        ].to_string(index=False)
    )
    print("\nSaved:")
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    return run_summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
