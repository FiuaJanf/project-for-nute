"""Small pretrained image embedding probe for corrected 6.11 NUtE.

This is intentionally a probe, not a new project main line. It compares:

- hand_701: existing enhanced hand-crafted V10/PL1 features
- deep_embedding_only: pretrained ResNet18 image embedding
- hand_701_plus_deep_embedding: concatenated hand + embedding features

All metrics use the corrected 6.11 fixed group splits and validation-selected
model families. The script does not train a CNN from scratch.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("TORCH_HOME", str(Path.cwd() / "_torch_cache"))

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:  # pragma: no cover
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_HAND_FEATURES = (
    ROOT
    / "outputs"
    / "target_probe"
    / "nute_v10_pl1_enhanced_global_selection"
    / "_feature_cache"
    / "features__view_v10__plant_1__seed_42.csv"
)
DEFAULT_SPLITS_DIR = ROOT / "outputs" / "splits" / "nute_6_11_75_15_10"
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "target_probe" / "pretrained_embedding_probe_611"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", default=str(DEFAULT_HAND_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--view", default="V10")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--target", default="NUtE")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-mode", choices=["raw", "masked", "crop"], default="crop")
    parser.add_argument("--force-embedding", action="store_true")
    return parser


def normalize_path(values: pd.Series) -> pd.Series:
    return values.astype(str).str.replace("\\", "/", regex=False)


def read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig")


def pearson(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(pd.Series(y_true).corr(pd.Series(y_pred), method="pearson"))


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(pd.Series(y_true).corr(pd.Series(y_pred), method="spearman"))


def load_base_frame(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str]]:
    split = read_csv(Path(args.splits_dir) / "fold_1.csv")
    split = split[
        split["view"].astype(str).str.upper().eq(args.view.upper())
        & split["plant"].astype(str).eq(str(args.plant))
    ].copy()
    split["image_path_key"] = normalize_path(split["image_path"])

    hand = read_csv(args.features_csv)
    hand["image_path_key"] = normalize_path(hand["image_path"])
    feature_cols = [c for c in hand.columns if c not in {"image_path", "image_path_key"}]
    feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(hand[c])]

    merged = split.merge(
        hand[["image_path_key", *feature_cols]],
        on="image_path_key",
        how="inner",
        validate="one_to_one",
    )
    merged = merged.dropna(subset=[args.target]).reset_index(drop=True)
    merged[feature_cols] = merged[feature_cols].replace([np.inf, -np.inf], np.nan)
    if len(merged) != len(split):
        raise ValueError(f"Feature merge lost rows: split={len(split)}, merged={len(merged)}")
    return merged, feature_cols


def extract_resnet18_embedding(
    df: pd.DataFrame,
    output_csv: Path,
    image_mode: str,
    batch_size: int,
    force: bool,
) -> tuple[pd.DataFrame | None, str | None]:
    if output_csv.exists() and not force:
        return read_csv(output_csv), None

    try:
        import torch
        from PIL import Image
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models

        from corn_nitrogen_ai.train_cnn import read_rgb_array
    except Exception as exc:  # pragma: no cover
        return None, f"torch/torchvision unavailable: {exc}"

    class ImageDataset(Dataset):
        def __init__(self, image_paths: list[str], transform: Any) -> None:
            self.image_paths = image_paths
            self.transform = transform

        def __len__(self) -> int:
            return len(self.image_paths)

        def __getitem__(self, idx: int):
            rgb = read_rgb_array(self.image_paths[idx], image_mode)
            image = Image.fromarray(rgb)
            return self.transform(image), idx

    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        transform = weights.transforms()
    except Exception as exc:
        return None, f"pretrained ResNet18 weights unavailable: {exc}"

    extractor = nn.Sequential(*list(model.children())[:-1])
    extractor.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor.to(device)

    paths = df["image_path"].astype(str).tolist()
    dataset = ImageDataset(paths, transform)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    features = np.zeros((len(df), 512), dtype=np.float32)
    with torch.no_grad():
        for batch_images, batch_indices in loader:
            batch_images = batch_images.to(device)
            batch_features = extractor(batch_images).flatten(1).cpu().numpy()
            idx = np.asarray(batch_indices, dtype=int)
            features[idx] = batch_features
            done = int(idx.max() + 1)
            if done == len(df) or done % (batch_size * 10) == 0:
                print(f"resnet18_{image_mode}: extracted {done}/{len(df)}")

    out = pd.DataFrame(features, columns=[f"resnet18_{image_mode}_{i:03d}" for i in range(512)])
    out.insert(0, "image_path", df["image_path"].astype(str).to_numpy())
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return out, None


def kbest_regression(k: int, model: object, n_features: int) -> Pipeline:
    k = max(1, min(k, n_features))
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(score_func=f_regression, k=k)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def scaled_regression(model: object) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def tree_regression(model: object) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def make_regression_candidates(n_features: int, seed: int) -> dict[str, object]:
    return {
        "ridge_alpha10": scaled_regression(Ridge(alpha=10.0)),
        "bayesian_ridge": scaled_regression(BayesianRidge()),
        "select80_svr_rbf_c1": kbest_regression(80, SVR(C=1.0, gamma="scale", epsilon=0.20), n_features),
        "select120_svr_rbf_c1": kbest_regression(120, SVR(C=1.0, gamma="scale", epsilon=0.20), n_features),
        "select200_svr_rbf_c1": kbest_regression(200, SVR(C=1.0, gamma="scale", epsilon=0.20), n_features),
        "extra_trees_300_sqrt_leaf2": tree_regression(
            ExtraTreesRegressor(
                n_estimators=300,
                random_state=seed,
                n_jobs=1,
                max_features="sqrt",
                min_samples_leaf=2,
            )
        ),
    }


def kbest_classifier(k: int, model: object, n_features: int) -> Pipeline:
    k = max(1, min(k, n_features))
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(score_func=f_classif, k=k)),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def tree_classifier(model: object) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )


def make_binary_candidates(n_features: int, seed: int) -> dict[str, object]:
    return {
        "select80_svm_linear_c0p1": kbest_classifier(
            80,
            SVC(kernel="linear", C=0.10, class_weight="balanced", probability=True, random_state=seed),
            n_features,
        ),
        "select80_svm_rbf_c0p1": kbest_classifier(
            80,
            SVC(C=0.10, gamma="scale", class_weight="balanced", probability=True, random_state=seed),
            n_features,
        ),
        "select120_svm_rbf_c0p1": kbest_classifier(
            120,
            SVC(C=0.10, gamma="scale", class_weight="balanced", probability=True, random_state=seed),
            n_features,
        ),
        "extra_trees_300_leaf5": tree_classifier(
            ExtraTreesClassifier(
                n_estimators=300,
                random_state=seed,
                n_jobs=1,
                max_features="sqrt",
                min_samples_leaf=5,
                class_weight="balanced",
            )
        ),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson": pearson(y_true, y_pred),
        "spearman": spearman(y_true, y_pred),
    }


def score_from_classifier(model: object, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.shape[1] == 2:
            return np.asarray(proba[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float).ravel()
    return np.asarray(model.predict(x), dtype=float).ravel()


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if len(np.unique(y_true)) == 2:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        except ValueError:
            out["roc_auc"] = math.nan
    else:
        out["roc_auc"] = math.nan
    return out


def summarize_metric_rows(rows: list[dict[str, Any]], task: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    group_cols = ["task", "matrix", "model"]
    records: list[dict[str, Any]] = []
    for keys, sub in df.groupby(group_cols):
        rec = dict(zip(group_cols, keys))
        for split_name in ["train", "val", "test"]:
            part = sub[sub["split"].eq(split_name)]
            if part.empty:
                continue
            for metric in [c for c in part.columns if c not in {*group_cols, "fold", "split"}]:
                if pd.api.types.is_numeric_dtype(part[metric]):
                    rec[f"{split_name}_{metric}"] = float(part[metric].mean())
        rec["folds"] = int(sub[sub["split"].eq("test")]["fold"].nunique())
        if task == "regression":
            rec["selection_metric"] = rec.get("val_rmse", math.inf)
        else:
            rec["train_val_balanced_accuracy_gap"] = float(
                rec.get("train_balanced_accuracy", math.nan) - rec.get("val_balanced_accuracy", math.nan)
            )
            rec["train_val_auc_gap"] = float(rec.get("train_roc_auc", math.nan) - rec.get("val_roc_auc", math.nan))
            rec["selection_metric"] = rec.get("val_balanced_accuracy", -math.inf)
        records.append(rec)
    summary = pd.DataFrame(records)
    if task == "regression":
        return summary.sort_values(["matrix", "selection_metric"], ascending=[True, True]).reset_index(drop=True)
    return summary.sort_values(["matrix", "selection_metric", "val_roc_auc"], ascending=[True, False, False]).reset_index(drop=True)


def train_median_labels(values: np.ndarray, threshold: float) -> np.ndarray:
    return (values > threshold).astype(int)


def evaluate_regression_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    matrix_name: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    candidates = make_regression_candidates(len(feature_cols), args.seed)

    for fold in range(1, args.n_folds + 1):
        fold_df = df.copy()
        split = read_csv(Path(args.splits_dir) / f"fold_{fold}.csv")
        split = split[
            split["view"].astype(str).str.upper().eq(args.view.upper())
            & split["plant"].astype(str).eq(str(args.plant))
        ][["image_path", f"fold_{fold}"]].copy()
        split["image_path_key"] = normalize_path(split["image_path"])
        split = split.drop(columns=["image_path"])
        fold_df = fold_df.drop(columns=[c for c in fold_df.columns if c.startswith("fold_")], errors="ignore")
        fold_df = fold_df.merge(split, on="image_path_key", how="left", validate="one_to_one")
        fold_col = f"fold_{fold}"
        y = pd.to_numeric(fold_df[args.target], errors="coerce").to_numpy(dtype=float)

        for model_name, estimator in candidates.items():
            model = clone(estimator)
            train_mask = fold_df[fold_col].eq("train").to_numpy()
            model.fit(fold_df.loc[train_mask, feature_cols], y[train_mask])
            for split_name in ["train", "val", "test"]:
                mask = fold_df[fold_col].eq(split_name).to_numpy()
                pred = np.asarray(model.predict(fold_df.loc[mask, feature_cols]), dtype=float)
                m = regression_metrics(y[mask], pred)
                rows.append(
                    {
                        "task": "regression",
                        "matrix": matrix_name,
                        "model": model_name,
                        "fold": fold,
                        "split": split_name,
                        **m,
                    }
                )
                if split_name == "test":
                    out = fold_df.loc[
                        mask,
                        [
                            "sample_id",
                            "image_path",
                            "plot_id",
                            "rep",
                            "nitrogen",
                            "view",
                            "plant",
                            "variety",
                            "group_plot_rep_n",
                        ],
                    ].copy()
                    out["task"] = "regression"
                    out["matrix"] = matrix_name
                    out["model"] = model_name
                    out["fold"] = fold
                    out["y_true"] = y[mask]
                    out["y_pred"] = pred
                    predictions.append(out)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def evaluate_binary_matrix(
    df: pd.DataFrame,
    feature_cols: list[str],
    matrix_name: str,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    predictions: list[pd.DataFrame] = []
    candidates = make_binary_candidates(len(feature_cols), args.seed)

    for fold in range(1, args.n_folds + 1):
        fold_df = df.copy()
        split = read_csv(Path(args.splits_dir) / f"fold_{fold}.csv")
        split = split[
            split["view"].astype(str).str.upper().eq(args.view.upper())
            & split["plant"].astype(str).eq(str(args.plant))
        ][["image_path", f"fold_{fold}"]].copy()
        split["image_path_key"] = normalize_path(split["image_path"])
        split = split.drop(columns=["image_path"])
        fold_df = fold_df.drop(columns=[c for c in fold_df.columns if c.startswith("fold_")], errors="ignore")
        fold_df = fold_df.merge(split, on="image_path_key", how="left", validate="one_to_one")
        fold_col = f"fold_{fold}"
        y_value = pd.to_numeric(fold_df[args.target], errors="coerce").to_numpy(dtype=float)
        train_groups = (
            fold_df[fold_df[fold_col].eq("train")][["group_plot_rep_n", args.target]]
            .drop_duplicates()
            .reset_index(drop=True)
        )
        threshold = float(pd.to_numeric(train_groups[args.target], errors="coerce").quantile(0.50))
        y_label = train_median_labels(y_value, threshold)

        for model_name, estimator in candidates.items():
            model = clone(estimator)
            train_mask = fold_df[fold_col].eq("train").to_numpy()
            model.fit(fold_df.loc[train_mask, feature_cols], y_label[train_mask])
            for split_name in ["train", "val", "test"]:
                mask = fold_df[fold_col].eq(split_name).to_numpy()
                x_part = fold_df.loc[mask, feature_cols]
                pred = np.asarray(model.predict(x_part), dtype=int)
                score = score_from_classifier(model, x_part)
                m = binary_metrics(y_label[mask], pred, score)
                rows.append(
                    {
                        "task": "binary",
                        "matrix": matrix_name,
                        "model": model_name,
                        "fold": fold,
                        "split": split_name,
                        "threshold": threshold,
                        **m,
                    }
                )
                if split_name == "test":
                    out = fold_df.loc[
                        mask,
                        [
                            "sample_id",
                            "image_path",
                            "plot_id",
                            "rep",
                            "nitrogen",
                            "view",
                            "plant",
                            "variety",
                            "group_plot_rep_n",
                        ],
                    ].copy()
                    out["task"] = "binary"
                    out["matrix"] = matrix_name
                    out["model"] = model_name
                    out["fold"] = fold
                    out["threshold"] = threshold
                    out["y_value"] = y_value[mask]
                    out["y_true"] = y_label[mask]
                    out["y_pred"] = pred
                    out["y_score"] = score
                    predictions.append(out)
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)


def selected_by_validation(summary: pd.DataFrame, task: str) -> pd.DataFrame:
    selected: list[pd.Series] = []
    for matrix, sub in summary.groupby("matrix"):
        if task == "regression":
            best = sub.sort_values("val_rmse", ascending=True).iloc[0]
        else:
            best = sub.sort_values(["val_balanced_accuracy", "val_roc_auc"], ascending=[False, False]).iloc[0]
        selected.append(best)
    return pd.DataFrame(selected).reset_index(drop=True)


def write_quick_report(
    out_dir: Path,
    run_info: dict[str, Any],
    reg_selected: pd.DataFrame,
    bin_selected: pd.DataFrame,
) -> None:
    lines = [
        "# Pretrained Embedding Probe 6.11",
        "",
        f"- Status: `{run_info['embedding_status']}`",
        f"- Deep model: `{run_info.get('deep_model', 'none')}`",
        f"- Image mode: `{run_info.get('image_mode', 'none')}`",
        f"- Rows: `{run_info['rows']}`",
        "",
        "## Regression Validation-Selected",
        "",
        "| Matrix | Selected model | Val RMSE | Test MAE | Test RMSE | Test R2 | Test Pearson | Test Spearman |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in reg_selected.iterrows():
        lines.append(
            f"| {row['matrix']} | `{row['model']}` | {row['val_rmse']:.3f} | "
            f"{row['test_mae']:.3f} | {row['test_rmse']:.3f} | {row['test_r2']:.3f} | "
            f"{row['test_pearson']:.3f} | {row['test_spearman']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Binary Median High/Low Validation-Selected",
            "",
            "| Matrix | Selected model | Val Bal Acc | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Train-Val AUC Gap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, row in bin_selected.iterrows():
        lines.append(
            f"| {row['matrix']} | `{row['model']}` | {row['val_balanced_accuracy']:.3f} | "
            f"{row['test_accuracy']:.3f} | {row['test_balanced_accuracy']:.3f} | "
            f"{row['test_macro_f1']:.3f} | {row['test_roc_auc']:.3f} | "
            f"{row['train_val_auc_gap']:.3f} |"
        )
    (out_dir / "PRETRAINED_EMBEDDING_PROBE_611.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, hand_cols = load_base_frame(args)
    embedding_csv = out_dir / f"resnet18_{args.image_mode}_embedding.csv"
    deep, skip_reason = extract_resnet18_embedding(
        df,
        embedding_csv,
        args.image_mode,
        args.batch_size,
        args.force_embedding,
    )

    matrices: dict[str, list[str]] = {
        "hand_701": hand_cols,
    }
    run_info: dict[str, Any] = {
        "target": args.target,
        "view": args.view,
        "plant": args.plant,
        "rows": int(len(df)),
        "hand_features": int(len(hand_cols)),
        "splits_dir": str(Path(args.splits_dir)),
        "features_csv": str(Path(args.features_csv)),
        "image_mode": args.image_mode,
    }

    if deep is None:
        run_info["embedding_status"] = "skipped"
        run_info["skip_reason"] = skip_reason
    else:
        deep = deep.copy()
        deep["image_path_key"] = normalize_path(deep["image_path"])
        deep_cols = [c for c in deep.columns if c.startswith(f"resnet18_{args.image_mode}_")]
        df = df.merge(deep[["image_path_key", *deep_cols]], on="image_path_key", how="inner", validate="one_to_one")
        df[deep_cols] = df[deep_cols].replace([np.inf, -np.inf], np.nan)
        matrices["deep_embedding_only"] = deep_cols
        matrices["hand_701_plus_deep_embedding"] = [*hand_cols, *deep_cols]
        run_info["embedding_status"] = "ok"
        run_info["deep_model"] = "torchvision_resnet18_imagenet1k_v1"
        run_info["deep_features"] = int(len(deep_cols))
        run_info["embedding_csv"] = str(embedding_csv)

    all_reg_metrics: list[pd.DataFrame] = []
    all_reg_predictions: list[pd.DataFrame] = []
    all_bin_metrics: list[pd.DataFrame] = []
    all_bin_predictions: list[pd.DataFrame] = []

    for matrix_name, feature_cols in matrices.items():
        print(f"Evaluating regression matrix={matrix_name} features={len(feature_cols)}")
        reg_metrics, reg_pred = evaluate_regression_matrix(df, feature_cols, matrix_name, args)
        all_reg_metrics.append(reg_metrics)
        all_reg_predictions.append(reg_pred)
        print(f"Evaluating binary matrix={matrix_name} features={len(feature_cols)}")
        bin_metrics, bin_pred = evaluate_binary_matrix(df, feature_cols, matrix_name, args)
        all_bin_metrics.append(bin_metrics)
        all_bin_predictions.append(bin_pred)

    reg_metrics_df = pd.concat(all_reg_metrics, ignore_index=True)
    bin_metrics_df = pd.concat(all_bin_metrics, ignore_index=True)
    reg_predictions_df = pd.concat(all_reg_predictions, ignore_index=True)
    bin_predictions_df = pd.concat(all_bin_predictions, ignore_index=True)

    reg_summary = summarize_metric_rows(reg_metrics_df.to_dict(orient="records"), "regression")
    bin_summary = summarize_metric_rows(bin_metrics_df.to_dict(orient="records"), "binary")
    reg_selected = selected_by_validation(reg_summary, "regression")
    bin_selected = selected_by_validation(bin_summary, "binary")

    reg_metrics_df.to_csv(out_dir / "regression_fold_metrics.csv", index=False, encoding="utf-8-sig")
    reg_summary.to_csv(out_dir / "regression_model_summary.csv", index=False, encoding="utf-8-sig")
    reg_selected.to_csv(out_dir / "regression_validation_selected.csv", index=False, encoding="utf-8-sig")
    reg_predictions_df.to_csv(out_dir / "regression_test_predictions.csv", index=False, encoding="utf-8-sig")

    bin_metrics_df.to_csv(out_dir / "binary_fold_metrics.csv", index=False, encoding="utf-8-sig")
    bin_summary.to_csv(out_dir / "binary_model_summary.csv", index=False, encoding="utf-8-sig")
    bin_selected.to_csv(out_dir / "binary_validation_selected.csv", index=False, encoding="utf-8-sig")
    bin_predictions_df.to_csv(out_dir / "binary_test_predictions.csv", index=False, encoding="utf-8-sig")

    run_info["matrices"] = {name: len(cols) for name, cols in matrices.items()}
    run_info["regression_selection_rule"] = "lowest mean validation RMSE across fixed folds"
    run_info["binary_selection_rule"] = "highest mean validation balanced accuracy across fixed folds"
    with (out_dir / "run_info.json").open("w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    write_quick_report(out_dir, run_info, reg_selected, bin_selected)
    print(f"Wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
