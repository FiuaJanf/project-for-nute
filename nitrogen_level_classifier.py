"""Train a low/medium/high nitrogen classifier without changing regression demos.

Default task:
    predict leaf nitrogen concentration level from R3 / PL1 image features.

The default `quantile` label mode defines low/medium/high by training-fold
tertiles of measured leaf nitrogen concentration, so each fold's validation and
test labels are derived without looking at validation/test labels for threshold
selection.

Examples:
    python -B nitrogen_level_classifier.py train
    python -B nitrogen_level_classifier.py predict --image path/to/leaf.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from corn_nitrogen_ai.features import extract_features_for_metadata, extract_image_features
from corn_nitrogen_ai.metadata import build_metadata
from corn_nitrogen_ai.train_ml import (
    FEATURE_SETS,
    _filter_metadata,
    _indices_from_split_file,
    select_feature_columns,
)


CLASS_NAMES = ["低氮", "中氮", "高氮"]
DEFAULT_FEATURES = (
    "outputs/nitrogen_level_classifier/enhanced_optimization/enhanced_features.csv"
)
DEFAULT_SPLITS = "outputs/splits/leaf_nitrogen_concentration_75_15_10"
DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/r3_pl1_quantile"
DEFAULT_MODEL_BUNDLE = "outputs/nitrogen_level_classifier/resnet18_features/final_hand_model_bundle.joblib"


def majority_vote(predictions: list[np.ndarray]) -> np.ndarray:
    """Return row-wise majority vote for 0/1/2 class predictions."""
    if not predictions:
        raise ValueError("majority_vote requires at least one prediction array.")
    stacked = np.vstack([np.asarray(pred, dtype=int) for pred in predictions])
    out = []
    for col in stacked.T:
        counts = np.bincount(col, minlength=3)
        winners = np.flatnonzero(counts == counts.max())
        if len(winners) == 1:
            out.append(int(winners[0]))
        else:
            avg = float(np.mean(col))
            out.append(int(min(winners, key=lambda candidate: abs(candidate - avg))))
    return np.asarray(out, dtype=int)


class FeatureSubsetHardVoteClassifier:
    """Hard-vote classifier whose members can use different feature subsets."""

    def __init__(self, entries: list[dict[str, object]]) -> None:
        if not entries:
            raise ValueError("FeatureSubsetHardVoteClassifier requires entries.")
        self.entries = entries

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = []
        for entry in self.entries:
            model = entry["model"]
            feature_cols = list(entry["feature_cols"])
            predictions.append(np.asarray(model.predict(X[feature_cols]), dtype=int))
        return majority_vote(predictions)


class MultiResolutionSubspaceEnsemble:
    """Average calibrated probabilities from fixed and random feature subsets."""

    def __init__(self, entries: list[dict[str, object]]) -> None:
        if not entries:
            raise ValueError("MultiResolutionSubspaceEnsemble requires entries.")
        self.entries = entries

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probabilities = []
        for entry in self.entries:
            model = entry["model"]
            feature_cols = list(entry["feature_cols"])
            probabilities.append(np.asarray(model.predict_proba(X[feature_cols]), dtype=float))
        return np.mean(probabilities, axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")

    train = subparsers.add_parser("train", help="Train and evaluate the classifier.")
    train.add_argument("--image-root", default="image")
    train.add_argument("--phenotype-file", default=None)
    train.add_argument("--target", default=None)
    train.add_argument("--features-csv", default=DEFAULT_FEATURES)
    train.add_argument("--splits-dir", default=DEFAULT_SPLITS)
    train.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    train.add_argument("--view", default="R3")
    train.add_argument("--plant", default="1")
    train.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    train.add_argument("--n-folds", type=int, default=5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument(
        "--label-mode",
        choices=["quantile", "fixed", "treatment"],
        default="quantile",
        help=(
            "quantile: measured leaf N tertiles from train split; "
            "fixed: use --low-threshold/--high-threshold; "
            "treatment: classify 0N/LN/HN treatment labels."
        ),
    )
    train.add_argument("--low-threshold", type=float, default=1.0)
    train.add_argument("--high-threshold", type=float, default=1.6)
    train.add_argument("--force-features", action="store_true")

    predict = subparsers.add_parser("predict", help="Predict nitrogen level for images.")
    predict.add_argument("--model-bundle", default=DEFAULT_MODEL_BUNDLE)
    predict.add_argument("--image", dest="images", action="append", default=[])
    predict.add_argument("positional_images", nargs="*")

    return parser


def make_classifiers(seed: int) -> dict[str, object]:
    """Create a small classifier pool for tabular image features."""
    tree_count = 300
    logistic = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=seed,
                ),
            ),
        ]
    )
    rf = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=tree_count,
                    random_state=seed,
                    n_jobs=1,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                ),
            ),
        ]
    )
    et = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=tree_count,
                    random_state=seed,
                    n_jobs=1,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    gb = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=180,
                    learning_rate=0.035,
                    max_depth=2,
                    min_samples_leaf=4,
                    subsample=0.85,
                    random_state=seed,
                ),
            ),
        ]
    )
    hgb = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=180,
                    learning_rate=0.035,
                    l2_regularization=0.1,
                    max_leaf_nodes=15,
                    min_samples_leaf=8,
                    random_state=seed,
                ),
            ),
        ]
    )
    vote = VotingClassifier(
        estimators=[
            ("logistic", logistic),
            ("rf", rf),
            ("et", et),
            ("gb", gb),
            ("hgb", hgb),
        ],
        voting="soft",
        weights=[1.0, 1.2, 1.2, 1.0, 1.0],
        n_jobs=1,
    )
    return {
        "dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
        "logistic_l2": logistic,
        "random_forest": rf,
        "extra_trees": et,
        "gradient_boosting": gb,
        "hist_gradient_boosting": hgb,
        "level_vote": vote,
    }


def load_dataset(args: argparse.Namespace) -> tuple[pd.DataFrame, list[str], str]:
    """Load metadata, features, selected feature columns, and target column."""
    metadata, target_col = build_metadata(args.image_root, args.phenotype_file, args.target)
    metadata = _filter_metadata(metadata, args.view, args.plant, limit=0, seed=args.seed)
    if metadata.empty:
        raise ValueError("No samples remain after view/plant filtering.")

    features_csv = Path(args.features_csv)
    features = extract_features_for_metadata(
        metadata,
        features_csv,
        limit=0,
        force=args.force_features,
    )
    df = metadata.merge(features, on="image_path", how="inner")
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    feature_cols = select_feature_columns(
        [col for col in df.columns if col.startswith("f_")],
        args.feature_set,
    )
    return df, feature_cols, target_col


def thresholds_from_train(y_train: np.ndarray, args: argparse.Namespace) -> tuple[float, float]:
    """Return low/high cut points for concentration-based label modes."""
    if args.label_mode == "fixed":
        return float(args.low_threshold), float(args.high_threshold)
    q1, q2 = np.quantile(y_train.astype(float), [1 / 3, 2 / 3])
    return float(q1), float(q2)


def concentration_to_level(y: np.ndarray, low: float, high: float) -> np.ndarray:
    """Convert continuous concentration values into 0/1/2 level labels."""
    labels = np.ones(len(y), dtype=int)
    labels[y < low] = 0
    labels[y >= high] = 2
    return labels


def treatment_to_level(values: pd.Series) -> np.ndarray:
    """Map experimental nitrogen treatment labels to 0/1/2 levels."""
    mapping = {"0N": 0, "LN": 1, "HN": 2}
    normalized = values.astype(str).str.upper().str.strip()
    if not normalized.isin(mapping).all():
        bad = sorted(set(normalized[~normalized.isin(mapping)]))
        raise ValueError(f"Unexpected nitrogen treatment labels: {bad}")
    return normalized.map(mapping).astype(int).to_numpy()


def make_labels(
    df: pd.DataFrame,
    indices: np.ndarray,
    args: argparse.Namespace,
    thresholds: tuple[float, float] | None,
) -> np.ndarray:
    """Create class labels for selected rows."""
    if args.label_mode == "treatment":
        return treatment_to_level(df.iloc[indices]["nitrogen"])
    if thresholds is None:
        raise ValueError("Concentration label mode requires thresholds.")
    low, high = thresholds
    return concentration_to_level(df.iloc[indices]["target"].astype(float).to_numpy(), low, high)


def class_counts(labels: np.ndarray) -> dict[str, int]:
    """Return label counts using Chinese class names."""
    counts = np.bincount(labels, minlength=3)
    return {CLASS_NAMES[idx]: int(counts[idx]) for idx in range(3)}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def run_train(args: argparse.Namespace) -> dict[str, object]:
    """Run fixed-test five-fold classification and save a final bundle."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df, feature_cols, target_col = load_dataset(args)
    X = df[feature_cols]
    y_reg = df["target"].astype(float).to_numpy()

    metrics_rows: list[dict[str, object]] = []
    prediction_rows: list[pd.DataFrame] = []
    confusion_rows: list[dict[str, object]] = []
    best_by_fold: list[str] = []

    for fold in range(1, args.n_folds + 1):
        split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
        train_idx, val_idx, test_idx = _indices_from_split_file(df, split_csv, f"fold_{fold}")
        thresholds = None
        if args.label_mode != "treatment":
            thresholds = thresholds_from_train(y_reg[train_idx], args)

        y_train = make_labels(df, train_idx, args, thresholds)
        y_val = make_labels(df, val_idx, args, thresholds)
        y_test = make_labels(df, test_idx, args, thresholds)

        print(
            f"\nFold {fold}: label_mode={args.label_mode}, "
            f"thresholds={thresholds}, train_counts={class_counts(y_train)}"
        )
        classifiers = make_classifiers(args.seed + fold * 100)
        best_name = ""
        best_score = -np.inf

        for name, model in classifiers.items():
            print(f"Training {name}...")
            fitted = clone(model)
            fitted.fit(X.iloc[train_idx], y_train)
            pred_train = fitted.predict(X.iloc[train_idx])
            pred_val = fitted.predict(X.iloc[val_idx])
            pred_test = fitted.predict(X.iloc[test_idx])

            for split_name, truth, pred in [
                ("train", y_train, pred_train),
                ("val", y_val, pred_val),
                ("test", y_test, pred_test),
            ]:
                metrics_rows.append(
                    {
                        "fold": fold,
                        "model": name,
                        "split": split_name,
                        **evaluate(truth, pred),
                        "low_threshold": thresholds[0] if thresholds else None,
                        "high_threshold": thresholds[1] if thresholds else None,
                    }
                )

            val_score = evaluate(y_val, pred_val)["macro_f1"]
            if val_score > best_score:
                best_score = val_score
                best_name = name

            pred_df = df.iloc[test_idx][
                ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant", "variety"]
                if "variety" in df.columns
                else ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant"]
            ].copy()
            pred_df["fold"] = fold
            pred_df["model"] = name
            pred_df["y_true_level"] = y_test
            pred_df["y_pred_level"] = pred_test
            pred_df["true_level_name"] = [CLASS_NAMES[idx] for idx in y_test]
            pred_df["pred_level_name"] = [CLASS_NAMES[idx] for idx in pred_test]
            pred_df["leaf_nitrogen_concentration"] = y_reg[test_idx]
            prediction_rows.append(pred_df)

            cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
            for true_idx in range(3):
                for pred_idx in range(3):
                    confusion_rows.append(
                        {
                            "fold": fold,
                            "model": name,
                            "true_level": CLASS_NAMES[true_idx],
                            "pred_level": CLASS_NAMES[pred_idx],
                            "count": int(cm[true_idx, pred_idx]),
                        }
                    )

        best_by_fold.append(best_name)

    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    confusion = pd.DataFrame(confusion_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    selected = metrics[
        (metrics["split"] == "test")
        & metrics.apply(lambda row: row["model"] == best_by_fold[int(row["fold"]) - 1], axis=1)
    ].copy()
    selected_summary = (
        selected[["accuracy", "balanced_accuracy", "macro_f1"]]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"index": "stat"})
    )
    selected_summary.to_csv(output_dir / "selected_five_fold_summary.csv", index=False, encoding="utf-8-sig")

    val_mean = (
        metrics[metrics["split"] == "val"]
        .groupby("model")["macro_f1"]
        .mean()
        .sort_values(ascending=False)
    )
    final_model_name = str(val_mean.index[0])
    final_model = clone(make_classifiers(args.seed)[final_model_name])
    if args.label_mode == "treatment":
        final_thresholds = None
        y_final = treatment_to_level(df["nitrogen"])
    else:
        final_thresholds = thresholds_from_train(y_reg, args)
        y_final = concentration_to_level(y_reg, *final_thresholds)
    final_model.fit(X, y_final)

    bundle = {
        "model": final_model,
        "feature_cols": feature_cols,
        "target_column": str(target_col),
        "label_mode": args.label_mode,
        "class_names": CLASS_NAMES,
        "thresholds": final_thresholds,
        "best_model": final_model_name,
        "feature_set": args.feature_set,
    }
    joblib.dump(bundle, output_dir / "final_model_bundle.joblib")

    summary = {
        "target_column": str(target_col),
        "label_mode": args.label_mode,
        "view": args.view,
        "plant": args.plant,
        "feature_set": args.feature_set,
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "best_models_by_fold": best_by_fold,
        "final_model": final_model_name,
        "final_thresholds": final_thresholds,
        "selected_five_fold": selected_summary.to_dict(orient="records"),
        "metrics_csv": str(output_dir / "metrics.csv"),
        "predictions_csv": str(output_dir / "predictions.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "model_bundle": str(output_dir / "final_model_bundle.joblib"),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nSelected validation-chosen five-fold summary:")
    print(selected_summary.to_string(index=False))
    print("\nMean validation macro-F1 by model:")
    print(val_mean.to_string())
    print("\nSaved:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def run_predict(args: argparse.Namespace) -> pd.DataFrame:
    """Predict level labels for one or more images."""
    bundle_path = Path(args.model_bundle)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = list(bundle["feature_cols"])
    class_names = list(bundle.get("class_names", CLASS_NAMES))

    images = [*args.images, *args.positional_images]
    if not images:
        raise ValueError("Please provide at least one image path.")
    rows = []
    for image_path in images:
        features = extract_image_features(image_path)
        X = pd.DataFrame([features])
        for col in feature_cols:
            if col not in X.columns:
                X[col] = pd.NA
        label = int(model.predict(X[feature_cols])[0])
        row = {
            "image_path": image_path,
            "predicted_level": class_names[label],
            "predicted_level_id": label,
            "model": bundle.get("best_model", "classifier"),
            "label_mode": bundle.get("label_mode", "unknown"),
        }
        if hasattr(model, "predict_proba"):
            proba = np.asarray(model.predict_proba(X[feature_cols]))[0]
            for idx, name in enumerate(class_names):
                row[f"prob_{name}"] = float(proba[idx]) if idx < len(proba) else np.nan
        rows.append(row)
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    return result


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        args = parser.parse_args(["train"])
    if args.command == "train":
        run_train(args)
    elif args.command == "predict":
        run_predict(args)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
