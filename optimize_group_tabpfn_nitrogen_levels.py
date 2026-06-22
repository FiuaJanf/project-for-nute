"""TabPFN probe for group-level true nitrogen level classification.

The main refit ensemble remains the reportable baseline. This script tests
TabPFN as an external small-tabular-data algorithm under the same grouped
train/validation/test protocol and the same train-fold nitrogen thresholds.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from corn_nitrogen_ai.train_group_aggregate import indices_from_split_file
from nitrogen_level_classifier import concentration_to_level, thresholds_from_train
from optimize_group_ensemble_nitrogen_levels import (
    DEFAULT_ENHANCED_FEATURES,
    DEFAULT_GROUP_FEATURES,
    DEFAULT_SPLIT_META,
    DEFAULT_SPLITS_DIR,
    LEVEL_NAMES,
    build_enriched_group_features,
    hard_vote,
    metrics,
)

try:
    from tabpfn import TabPFNClassifier
except Exception:  # pragma: no cover - optional dependency
    TabPFNClassifier = None


DEFAULT_OUTPUT_DIR = "outputs/nitrogen_level_classifier/group_tabpfn_optimization"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features", default=DEFAULT_GROUP_FEATURES)
    parser.add_argument("--enhanced-features", default=DEFAULT_ENHANCED_FEATURES)
    parser.add_argument("--unet-features", default=None)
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
    parser.add_argument("--feature-groups", default="all")
    parser.add_argument("--split-meta", default=DEFAULT_SPLIT_META)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--k-values",
        default="128,256,500",
        help="Comma-separated SelectKBest feature counts. Keep <=500 for TabPFN pretraining limits.",
    )
    parser.add_argument(
        "--n-estimators-values",
        default="4",
        help="Comma-separated TabPFN n_estimators values.",
    )
    parser.add_argument(
        "--fit-mode",
        default="fit_preprocessors",
        choices=["low_memory", "fit_preprocessors", "fit_with_cache", "batched"],
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--selection-metric",
        choices=["accuracy", "balanced_accuracy", "macro_f1"],
        default="accuracy",
    )
    return parser


def parse_int_list(values: str) -> list[int]:
    return [int(item.strip()) for item in values.split(",") if item.strip()]


def build_tabpfn_member(k: int, n_estimators: int, seed: int, args: argparse.Namespace) -> Pipeline:
    if TabPFNClassifier is None:
        raise ImportError("tabpfn is not installed.")
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            (
                "model",
                TabPFNClassifier(
                    n_estimators=n_estimators,
                    device=args.device,
                    fit_mode=args.fit_mode,
                    random_state=seed,
                    n_preprocessing_jobs=1,
                    show_progress_bar=False,
                ),
            ),
        ]
    )


def aligned_proba(model: Pipeline, X: pd.DataFrame, n_classes: int = 3) -> np.ndarray:
    proba = np.asarray(model.predict_proba(X), dtype=float)
    classes = np.asarray(getattr(model.named_steps["model"], "classes_", np.arange(n_classes)), dtype=int)
    out = np.zeros((len(X), n_classes), dtype=float)
    for src_idx, cls in enumerate(classes):
        if 0 <= int(cls) < n_classes:
            out[:, int(cls)] = proba[:, src_idx]
    return out


def soft_vote(probas: list[np.ndarray], selected: list[int] | None = None) -> np.ndarray:
    if selected is None:
        selected = list(range(len(probas)))
    return np.argmax(np.mean([probas[idx] for idx in selected], axis=0), axis=1).astype(int)


def weighted_vote(
    probas: list[np.ndarray],
    weights: np.ndarray,
    selected: list[int] | None = None,
) -> np.ndarray:
    if selected is None:
        selected = list(range(len(probas)))
    selected_weights = np.asarray(weights[selected], dtype=float)
    if selected_weights.sum() <= 0:
        selected_weights = np.ones(len(selected), dtype=float)
    selected_weights = selected_weights / selected_weights.sum()
    stacked = np.stack([probas[idx] for idx in selected], axis=0)
    return np.argmax(np.tensordot(selected_weights, stacked, axes=(0, 0)), axis=1).astype(int)


def member_specs(args: argparse.Namespace) -> list[dict[str, int | str]]:
    specs: list[dict[str, int | str]] = []
    for k in parse_int_list(args.k_values):
        for n_estimators in parse_int_list(args.n_estimators_values):
            specs.append(
                {
                    "name": f"tabpfn_k{k}_e{n_estimators}",
                    "k": int(k),
                    "n_estimators": int(n_estimators),
                }
            )
    return specs


def ensemble_rows(
    predictions: list[np.ndarray],
    probas: list[np.ndarray],
    val_scores: list[tuple[float, int, str]],
    weights: np.ndarray,
) -> dict[str, np.ndarray]:
    ranked = sorted(val_scores, reverse=True)
    out = {
        "tabpfn_hard_all": hard_vote(predictions),
        "tabpfn_soft_all": soft_vote(probas),
        "tabpfn_weighted_all": weighted_vote(probas, weights),
    }
    for top_n in [1, 2, 3, 5]:
        selected = [idx for _, idx, _ in ranked[:top_n]]
        out[f"tabpfn_soft_val_top{top_n}"] = soft_vote(probas, selected)
        out[f"tabpfn_weighted_val_top{top_n}"] = weighted_vote(probas, weights, selected)
    return out


def evaluate_fold(
    df: pd.DataFrame,
    feature_cols: list[str],
    fold: int,
    args: argparse.Namespace,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    train_idx, val_idx, test_idx = indices_from_split_file(df, split_csv, f"fold_{fold}")
    fit_idx = np.concatenate([train_idx, val_idx])
    y_reg = df["target"].astype(float).to_numpy()
    threshold_args = argparse.Namespace(label_mode="quantile")
    thresholds = thresholds_from_train(y_reg[train_idx], threshold_args)
    y_train = concentration_to_level(y_reg[train_idx], *thresholds)
    y_val = concentration_to_level(y_reg[val_idx], *thresholds)
    y_fit = concentration_to_level(y_reg[fit_idx], *thresholds)
    y_test = concentration_to_level(y_reg[test_idx], *thresholds)
    X_train = df.iloc[train_idx][feature_cols]
    X_val = df.iloc[val_idx][feature_cols]
    X_fit = df.iloc[fit_idx][feature_cols]
    X_test = df.iloc[test_idx][feature_cols]

    specs = member_specs(args)
    val_predictions: list[np.ndarray] = []
    val_probas: list[np.ndarray] = []
    val_scores: list[tuple[float, int, str]] = []
    weights: list[float] = []
    member_val_preds: dict[str, np.ndarray] = {}
    member_test_preds: dict[str, np.ndarray] = {}
    refit_predictions: list[np.ndarray] = []
    refit_probas: list[np.ndarray] = []

    for idx, spec in enumerate(specs):
        k = min(int(spec["k"]), len(feature_cols))
        model = build_tabpfn_member(
            k=k,
            n_estimators=int(spec["n_estimators"]),
            seed=args.seed + fold * 100 + idx,
            args=args,
        )
        model.fit(X_train, y_train)
        pred_val = np.asarray(model.predict(X_val), dtype=int).ravel()
        proba_val = aligned_proba(model, X_val)
        val_metric = metrics(y_val, pred_val)[args.selection_metric]
        name = str(spec["name"])
        val_predictions.append(pred_val)
        val_probas.append(proba_val)
        val_scores.append((val_metric, idx, name))
        weights.append(max(0.0, val_metric - 1.0 / 3.0))
        member_val_preds[name] = pred_val

        refit_model = build_tabpfn_member(
            k=k,
            n_estimators=int(spec["n_estimators"]),
            seed=args.seed + 9000 + fold * 100 + idx,
            args=args,
        )
        refit_model.fit(X_fit, y_fit)
        pred_test = np.asarray(refit_model.predict(X_test), dtype=int).ravel()
        member_test_preds[name] = pred_test
        refit_predictions.append(pred_test)
        refit_probas.append(aligned_proba(refit_model, X_test))

    weight_array = np.asarray(weights, dtype=float)
    val_ensembles = ensemble_rows(val_predictions, val_probas, val_scores, weight_array)
    test_ensembles = ensemble_rows(refit_predictions, refit_probas, val_scores, weight_array)

    fold_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    paired_predictions = {
        **{name: (member_val_preds[name], member_test_preds[name]) for name in member_val_preds},
        **{name: (val_ensembles[name], test_ensembles[name]) for name in val_ensembles},
    }

    for name, (pred_val, pred_test) in paired_predictions.items():
        row = {
            "fold": fold,
            "model": name,
            "refit": True,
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


def summarize(fold_rows: list[dict[str, object]], selection_metric: str) -> pd.DataFrame:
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
    val_metric = f"val_{selection_metric}"
    test_metric = f"test_{selection_metric}"
    return means.merge(stds, on="model", how="left").sort_values(
        [val_metric, test_metric], ascending=False
    )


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
        print(f"Evaluating TabPFN refit fold {fold}/{args.n_folds} ...", flush=True)
        rows, cm_rows = evaluate_fold(df, feature_cols, fold, args)
        fold_rows.extend(rows)
        confusion_rows.extend(cm_rows)

    fold_df = pd.DataFrame(fold_rows)
    summary = summarize(fold_rows, args.selection_metric).reset_index(drop=True)
    confusion = pd.DataFrame(confusion_rows)
    fold_df.to_csv(output_dir / "fold_results.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    result = {
        "target_column": "Leaf nitrogen concentration",
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "member_count": int(len(member_specs(args))),
        "selection_metric": args.selection_metric,
        "best_by_validation": summary.iloc[0].to_dict(),
        "best_observed_test": summary.sort_values("test_macro_f1", ascending=False).iloc[0].to_dict(),
        "strict_selection_note": f"Use best_by_validation for the fair model-selection number. It is selected by validation {args.selection_metric}.",
        "fold_results_csv": str(output_dir / "fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "feature_csv": str(output_dir / "enriched_group_features.csv"),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nTabPFN group summary:")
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
