"""Evaluate hard-vote ensembles for true nitrogen low/medium/high classification.

This script uses a focused set of SVM candidates that ranked well by validation
macro-F1 in `optimize_true_nitrogen_levels.py`. For each fold, it sorts candidates
by validation macro-F1, ensembles the top K candidates, and chooses K by mean
validation macro-F1. The fixed test set is used only for the final report.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from corn_nitrogen_ai.train_ml import _indices_from_split_file, select_feature_columns
from nitrogen_level_classifier import (
    CLASS_NAMES,
    DEFAULT_FEATURES,
    DEFAULT_SPLITS,
    FeatureSubsetHardVoteClassifier,
    concentration_to_level,
    load_dataset,
    thresholds_from_train,
)
from optimize_true_nitrogen_levels import make_pipeline


DEFAULT_OUTPUT = "outputs/nitrogen_level_classifier/true_level_svm_ensemble"


@dataclass(frozen=True)
class SvmSpec:
    """One SVM candidate."""

    feature_set: str
    selector: str
    model_name: str

    @property
    def name(self) -> str:
        return f"{self.feature_set}__{self.selector}__{self.model_name}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--features-csv", default=DEFAULT_FEATURES)
    parser.add_argument("--splits-dir", default=DEFAULT_SPLITS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--view", default="R3")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true")
    return parser


def focused_specs() -> list[SvmSpec]:
    """Validation-ranked candidates from previous SVM tuning."""
    return [
        SvmSpec("color_texture", "f60", "svc_rbf_c1"),
        SvmSpec("color", "f160", "svc_rbf_c5"),
        SvmSpec("color", "f40", "svc_rbf_c05"),
        SvmSpec("color", "f60", "svc_rbf_c1"),
        SvmSpec("all", "f20", "svc_rbf_c1"),
        SvmSpec("all", "f120", "svc_rbf_c05"),
        SvmSpec("all", "f60", "svc_rbf_c2"),
        SvmSpec("all", "f60", "svc_rbf_c05"),
        SvmSpec("color_texture", "f40", "svc_rbf_c1"),
        SvmSpec("color_texture", "f80", "svc_rbf_c1"),
        SvmSpec("color_texture", "f120", "svc_rbf_c3"),
        SvmSpec("color", "f120", "svc_rbf_c2"),
    ]


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Return classification metrics."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def hard_vote(predictions: list[np.ndarray]) -> np.ndarray:
    """Majority vote with deterministic tie-breaking by average label value."""
    stacked = np.vstack(predictions)
    out = []
    for col in stacked.T:
        counts = np.bincount(col.astype(int), minlength=3)
        winners = np.flatnonzero(counts == counts.max())
        if len(winners) == 1:
            out.append(int(winners[0]))
        else:
            avg = float(np.mean(col))
            out.append(int(min(winners, key=lambda candidate: abs(candidate - avg))))
    return np.asarray(out, dtype=int)


def run(args: argparse.Namespace) -> dict[str, object]:
    """Run focused SVM ensemble search."""
    args.label_mode = "quantile"
    args.feature_set = "all"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, _, target_col = load_dataset(args)
    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    y_reg = df["target"].astype(float).to_numpy()
    specs = focused_specs()

    candidate_rows: list[dict[str, object]] = []
    ensemble_rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []

    for fold in range(1, args.n_folds + 1):
        print(f"Fold {fold}")
        train_idx, val_idx, test_idx = _indices_from_split_file(
            df,
            Path(args.splits_dir) / f"fold_{fold}.csv",
            f"fold_{fold}",
        )
        thresholds = thresholds_from_train(y_reg[train_idx], args)
        y_train = concentration_to_level(y_reg[train_idx], *thresholds)
        y_val = concentration_to_level(y_reg[val_idx], *thresholds)
        y_test = concentration_to_level(y_reg[test_idx], *thresholds)

        fold_predictions = []
        for spec_idx, spec in enumerate(specs, start=1):
            feature_cols = select_feature_columns(all_feature_cols, spec.feature_set)
            model = make_pipeline(
                spec.model_name,
                spec.selector,
                len(feature_cols),
                args.seed + fold * 100 + spec_idx,
            )
            fitted = clone(model)
            fitted.fit(df.iloc[train_idx][feature_cols], y_train)
            pred_val = fitted.predict(df.iloc[val_idx][feature_cols])
            pred_test = fitted.predict(df.iloc[test_idx][feature_cols])
            val_metrics = evaluate(y_val, pred_val)
            test_metrics = evaluate(y_test, pred_test)
            candidate_rows.append(
                {
                    "fold": fold,
                    "candidate": spec.name,
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                    **{f"test_{key}": value for key, value in test_metrics.items()},
                }
            )
            fold_predictions.append(
                {
                    "spec": spec,
                    "val_macro_f1": val_metrics["macro_f1"],
                    "pred_val": np.asarray(pred_val, dtype=int),
                    "pred_test": np.asarray(pred_test, dtype=int),
                }
            )

        ranked = sorted(fold_predictions, key=lambda item: item["val_macro_f1"], reverse=True)
        for k in range(1, len(ranked) + 1):
            pred_val = hard_vote([item["pred_val"] for item in ranked[:k]])
            pred_test = hard_vote([item["pred_test"] for item in ranked[:k]])
            val_metrics = evaluate(y_val, pred_val)
            test_metrics = evaluate(y_test, pred_test)
            ensemble_rows.append(
                {
                    "fold": fold,
                    "top_k": k,
                    "members": ";".join(item["spec"].name for item in ranked[:k]),
                    **{f"val_{key}": value for key, value in val_metrics.items()},
                    **{f"test_{key}": value for key, value in test_metrics.items()},
                }
            )
            cm = confusion_matrix(y_test, pred_test, labels=[0, 1, 2])
            for true_idx in range(3):
                for pred_idx in range(3):
                    confusion_rows.append(
                        {
                            "fold": fold,
                            "top_k": k,
                            "true_level": CLASS_NAMES[true_idx],
                            "pred_level": CLASS_NAMES[pred_idx],
                            "count": int(cm[true_idx, pred_idx]),
                        }
                    )

    candidates = pd.DataFrame(candidate_rows)
    ensembles = pd.DataFrame(ensemble_rows)
    confusion = pd.DataFrame(confusion_rows)
    ensemble_summary = (
        ensembles.groupby("top_k")[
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
        .reset_index()
        .sort_values(["val_macro_f1", "test_macro_f1"], ascending=False)
        .reset_index(drop=True)
    )

    candidates.to_csv(output_dir / "candidate_fold_results.csv", index=False, encoding="utf-8-sig")
    ensembles.to_csv(output_dir / "ensemble_fold_results.csv", index=False, encoding="utf-8-sig")
    ensemble_summary.to_csv(output_dir / "ensemble_summary.csv", index=False, encoding="utf-8-sig")
    confusion.to_csv(output_dir / "confusion_matrices.csv", index=False, encoding="utf-8-sig")

    best = ensemble_summary.iloc[0].to_dict()
    best_top_k = int(best["top_k"])
    candidate_mean = (
        candidates.groupby("candidate", as_index=False)["val_macro_f1"]
        .mean()
        .sort_values("val_macro_f1", ascending=False)
    )
    spec_by_name = {spec.name: spec for spec in specs}
    final_member_names = candidate_mean["candidate"].head(best_top_k).tolist()
    final_entries = []
    final_union_cols: list[str] = []
    final_thresholds = thresholds_from_train(y_reg, args)
    final_labels = concentration_to_level(y_reg, *final_thresholds)
    for member_idx, name in enumerate(final_member_names, start=1):
        spec = spec_by_name[str(name)]
        feature_cols = select_feature_columns(all_feature_cols, spec.feature_set)
        model = make_pipeline(
            spec.model_name,
            spec.selector,
            len(feature_cols),
            args.seed + member_idx,
        )
        model.fit(df[feature_cols], final_labels)
        final_entries.append(
            {
                "name": spec.name,
                "model": model,
                "feature_cols": feature_cols,
            }
        )
        for col in feature_cols:
            if col not in final_union_cols:
                final_union_cols.append(col)
    final_model = FeatureSubsetHardVoteClassifier(final_entries)
    bundle = {
        "model": final_model,
        "feature_cols": final_union_cols,
        "target_column": str(target_col),
        "label_mode": "quantile",
        "class_names": CLASS_NAMES,
        "thresholds": final_thresholds,
        "best_model": f"svm_hard_vote_top{best_top_k}",
        "feature_set": "mixed_validation_top_svm",
        "members": final_member_names,
        "selection_note": "top_k selected by mean validation macro-F1; final demo members selected by mean validation macro-F1 and fitted on all rows",
    }
    joblib.dump(bundle, output_dir / "final_model_bundle.joblib")

    run_summary = {
        "target_column": str(target_col),
        "label_mode": "quantile",
        "view": args.view,
        "plant": args.plant,
        "rows": int(len(df)),
        "candidate_count": int(len(specs)),
        "best_by_validation": best,
        "final_members": final_member_names,
        "final_thresholds": [float(final_thresholds[0]), float(final_thresholds[1])],
        "candidate_fold_results_csv": str(output_dir / "candidate_fold_results.csv"),
        "ensemble_fold_results_csv": str(output_dir / "ensemble_fold_results.csv"),
        "ensemble_summary_csv": str(output_dir / "ensemble_summary.csv"),
        "confusion_csv": str(output_dir / "confusion_matrices.csv"),
        "model_bundle": str(output_dir / "final_model_bundle.joblib"),
        "selection_note": "top_k selected by mean validation macro-F1; test metrics are reported after selection.",
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(run_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nEnsemble summary:")
    print(ensemble_summary.head(12).round(4).to_string(index=False))
    print("\nSaved:")
    print(json.dumps(run_summary, ensure_ascii=False, indent=2))
    return run_summary


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
