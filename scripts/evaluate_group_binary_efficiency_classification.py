"""Evaluate corrected 6.11 group-level high-vs-low NUtE/TotalN classification.

This uses the enriched multi-view/multi-plant group feature table produced by
`optimize_group_regression_refit_nitrogen.py`.  It is intended to check whether
binary high/low efficiency classification can approach 0.8 when multiple images
from the same plot/group are aggregated.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GROUP_FEATURES = (
    PROJECT_ROOT
    / "outputs/target_probe/group_nute_611_refit_enriched_unet_t052"
    / "enriched_group_regression_features.csv"
)
DEFAULT_SPLITS = PROJECT_ROOT / "outputs/splits/nute_6_11_75_15_10"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs/target_probe/group_binary_efficiency_classification_611"

META_COLS = {
    "group_plot_rep_n",
    "plot_id",
    "rep",
    "nitrogen",
    "variety",
    "target",
    "fold",
    "model",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-features-csv", default=str(DEFAULT_GROUP_FEATURES))
    parser.add_argument("--splits-dir", default=str(DEFAULT_SPLITS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--targets", default="NUtE")
    parser.add_argument("--modes", default="median_all,extreme_33,extreme_25")
    parser.add_argument("--cohorts", default="all")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models",
        default="select400_svm_rbf,select200_svm_rbf,select400_logistic_l2,extra_trees_700,hist_gbdt",
    )
    return parser


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def make_candidates(seed: int) -> dict[str, object]:
    def svm(k: int, c: float) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(score_func=f_classif, k=k)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        C=c,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=seed,
                    ),
                ),
            ]
        )

    def logistic(k: int, c: float) -> Pipeline:
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("select", SelectKBest(score_func=f_classif, k=k)),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=c,
                        class_weight="balanced",
                        max_iter=5000,
                        solver="lbfgs",
                    ),
                ),
            ]
        )

    return {
        "select200_svm_rbf": svm(200, 1.2),
        "select400_svm_rbf": svm(400, 1.2),
        "select800_svm_rbf": svm(800, 1.0),
        "select200_logistic_l2": logistic(200, 0.25),
        "select400_logistic_l2": logistic(400, 0.20),
        "extra_trees_700": ExtraTreesClassifier(
            n_estimators=700,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced",
        ),
        "random_forest_700": RandomForestClassifier(
            n_estimators=700,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=1,
            class_weight="balanced_subsample",
        ),
        "hist_gbdt": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=350,
                        learning_rate=0.030,
                        l2_regularization=0.05,
                        max_leaf_nodes=15,
                        min_samples_leaf=8,
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def thresholds(values: pd.Series, mode: str) -> tuple[float, float]:
    values = values.astype(float)
    if mode == "median_all":
        med = float(values.quantile(0.50))
        return med, med
    if mode == "extreme_33":
        return float(values.quantile(1 / 3)), float(values.quantile(2 / 3))
    if mode == "extreme_25":
        return float(values.quantile(0.25)), float(values.quantile(0.75))
    raise ValueError(f"Unsupported mode: {mode}")


def label_values(values: np.ndarray, mode: str, low_cut: float, high_cut: float) -> np.ndarray:
    labels = np.full(values.shape, -1, dtype=int)
    if mode == "median_all":
        labels[values <= high_cut] = 0
        labels[values > high_cut] = 1
    else:
        labels[values <= low_cut] = 0
        labels[values >= high_cut] = 1
    return labels


def score_from_estimator(model: object, x: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.shape[1] == 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(x), dtype=float).ravel()
    return np.asarray(model.predict(x), dtype=float).ravel()


def metric_row(y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, object]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out: dict[str, object] = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true == 1)) if len(y_true) else math.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_low": float(cm[0, 0] / cm[0].sum()) if cm[0].sum() else math.nan,
        "recall_high": float(cm[1, 1] / cm[1].sum()) if cm[1].sum() else math.nan,
        "confusion_matrix": json.dumps(cm.tolist()),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        out["roc_auc"] = math.nan
    return out


def indices_from_split_file(df: pd.DataFrame, split_csv: Path, fold_col: str) -> dict[str, np.ndarray]:
    split = pd.read_csv(split_csv)
    group_split = split[["group_plot_rep_n", fold_col]].drop_duplicates()
    counts = group_split.groupby("group_plot_rep_n")[fold_col].nunique()
    leaking = counts[counts > 1]
    if not leaking.empty:
        raise ValueError(f"Leaking groups in {split_csv}: {leaking.index.astype(str).tolist()[:5]}")
    merged = df[["group_plot_rep_n"]].merge(group_split, on="group_plot_rep_n", how="left", validate="one_to_one")
    if merged[fold_col].isna().any():
        raise ValueError(f"{int(merged[fold_col].isna().sum())} groups missing split labels.")
    return {
        "train": merged.index[merged[fold_col].eq("train")].to_numpy(),
        "val": merged.index[merged[fold_col].eq("val")].to_numpy(),
        "test": merged.index[merged[fold_col].eq("test")].to_numpy(),
    }


def target_values(df: pd.DataFrame, target: str) -> np.ndarray:
    if target == "target":
        return df["target"].astype(float).to_numpy()
    # The current enriched group feature file was generated for NUtE, so
    # `target` is NUtE.  TotalN needs a separate group feature file or a merge
    # from the 6.11 phenotype table; keep this script strict by default.
    if target.lower() == "nute":
        return df["target"].astype(float).to_numpy()
    raise ValueError(
        f"Group feature file only contains its generated target column. "
        f"Use target/NUtE here, or regenerate group features for {target!r}."
    )


def run_setting(
    df_in: pd.DataFrame,
    feature_cols: list[str],
    splits_dir: Path,
    target: str,
    mode: str,
    cohort: str,
    n_folds: int,
    candidates: dict[str, object],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df_in.copy()
    if cohort == "rep1":
        df = df[df["rep"].astype(int).eq(1)].reset_index(drop=True)
    elif cohort == "rep2":
        df = df[df["rep"].astype(int).eq(2)].reset_index(drop=True)
    elif cohort != "all":
        raise ValueError(f"Unsupported cohort: {cohort}")

    y_value = target_values(df, target)
    rows: list[dict[str, object]] = []
    pred_rows: list[pd.DataFrame] = []
    for fold in range(1, n_folds + 1):
        fold_col = f"fold_{fold}"
        idx = indices_from_split_file(df, splits_dir / f"fold_{fold}.csv", fold_col)
        low_cut, high_cut = thresholds(pd.Series(y_value[idx["train"]]), mode)
        y_label = label_values(y_value, mode, low_cut, high_cut)
        for name, estimator in candidates.items():
            model = clone(estimator)
            train_idx = idx["train"][y_label[idx["train"]] >= 0]
            if len(train_idx) < 20 or len(np.unique(y_label[train_idx])) < 2:
                continue
            model.fit(df.loc[train_idx, feature_cols], y_label[train_idx])
            for split_name in ["train", "val", "test"]:
                use_idx = idx[split_name][y_label[idx[split_name]] >= 0]
                if len(use_idx) == 0 or len(np.unique(y_label[use_idx])) < 2:
                    continue
                x_split = df.loc[use_idx, feature_cols]
                y_true = y_label[use_idx]
                y_pred = np.asarray(model.predict(x_split), dtype=int)
                y_score = score_from_estimator(model, x_split)
                rows.append(
                    {
                        "target": target,
                        "mode": mode,
                        "cohort": cohort,
                        "fold": fold,
                        "model": name,
                        "split": split_name,
                        "low_cut": low_cut,
                        "high_cut": high_cut,
                        **metric_row(y_true, y_pred, y_score),
                    }
                )
                if split_name == "test":
                    cols = [col for col in ["group_plot_rep_n", "plot_id", "rep", "nitrogen", "variety"] if col in df.columns]
                    out = df.loc[use_idx, cols].copy()
                    out["target"] = target
                    out["mode"] = mode
                    out["cohort"] = cohort
                    out["fold"] = fold
                    out["model"] = name
                    out["y_value"] = y_value[use_idx]
                    out["y_true"] = y_true
                    out["y_pred"] = y_pred
                    out["y_score"] = y_score
                    pred_rows.append(out)
    return pd.DataFrame(rows), pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame()


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    group_cols = ["target", "mode", "cohort", "model"]
    for keys, sub in metrics.groupby(group_cols):
        val = sub[sub["split"].eq("val")]
        test = sub[sub["split"].eq("test")]
        if val.empty or test.empty:
            continue
        rec = dict(zip(group_cols, keys))
        for prefix, frame in [("val", val), ("test", test)]:
            for metric_name in [
                "n",
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "roc_auc",
                "recall_low",
                "recall_high",
                "positive_rate",
            ]:
                rec[f"{prefix}_{metric_name}"] = float(pd.to_numeric(frame[metric_name], errors="coerce").mean())
        rec["folds"] = int(test["fold"].nunique())
        records.append(rec)
    return pd.DataFrame(records).sort_values(
        ["target", "cohort", "mode", "val_balanced_accuracy", "val_accuracy"],
        ascending=[True, True, True, False, False],
    )


def selected_by_validation(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, sub in summary.groupby(["target", "mode", "cohort"]):
        rows.append(sub.sort_values(["val_balanced_accuracy", "val_accuracy"], ascending=False).iloc[0])
    return pd.DataFrame(rows).sort_values(["target", "cohort", "mode"]).reset_index(drop=True)


def write_markdown(out_dir: Path, selected: pd.DataFrame, summary: pd.DataFrame) -> None:
    lines = [
        "# Corrected 6.11 Group-Level Binary Efficiency Classification",
        "",
        "| Target | Cohort | Label Mode | Selected Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC | Test N/fold |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in selected.iterrows():
        lines.append(
            "| {target} | {cohort} | {mode} | {model} | {test_accuracy:.3f} | {test_balanced_accuracy:.3f} | {test_macro_f1:.3f} | {test_roc_auc:.3f} | {test_n:.1f} |".format(
                **row.to_dict()
            )
        )
    lines.extend(
        [
            "",
            "## Exploratory Best By Test Accuracy",
            "",
            "| Target | Cohort | Label Mode | Best Test Model | Test Acc | Test Bal Acc | Test Macro-F1 | Test AUC |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, sub in summary.groupby(["target", "cohort", "mode"]):
        row = sub.sort_values(["test_accuracy", "test_balanced_accuracy"], ascending=False).iloc[0]
        lines.append(
            "| {target} | {cohort} | {mode} | {model} | {test_accuracy:.3f} | {test_balanced_accuracy:.3f} | {test_macro_f1:.3f} | {test_roc_auc:.3f} |".format(
                **row.to_dict()
            )
        )
    lines.append("")
    (out_dir / "GROUP_BINARY_CLASSIFICATION_SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    all_candidates = make_candidates(args.seed)
    models = split_csv(args.models)
    missing = [model for model in models if model not in all_candidates]
    if missing:
        raise ValueError(f"Unknown models: {missing}. Available: {sorted(all_candidates)}")
    candidates = {name: all_candidates[name] for name in models}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.group_features_csv)
    feature_cols = [
        col
        for col in df.columns
        if col not in META_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    start = time.time()
    metric_parts: list[pd.DataFrame] = []
    pred_parts: list[pd.DataFrame] = []
    for target in split_csv(args.targets):
        for cohort in split_csv(args.cohorts):
            for mode in split_csv(args.modes):
                print(f"Running group target={target}, cohort={cohort}, mode={mode}...")
                metrics, preds = run_setting(
                    df,
                    feature_cols,
                    Path(args.splits_dir),
                    target,
                    mode,
                    cohort,
                    args.n_folds,
                    candidates,
                )
                metric_parts.append(metrics)
                if not preds.empty:
                    pred_parts.append(preds)
    metrics = pd.concat(metric_parts, ignore_index=True)
    predictions = pd.concat(pred_parts, ignore_index=True) if pred_parts else pd.DataFrame()
    summary = summarize(metrics)
    selected = selected_by_validation(summary)

    metrics.to_csv(out_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out_dir / "model_summary.csv", index=False, encoding="utf-8-sig")
    selected.to_csv(out_dir / "validation_selected_summary.csv", index=False, encoding="utf-8-sig")
    write_markdown(out_dir, selected, summary)
    run_info = {
        "group_features_csv": str(Path(args.group_features_csv).resolve()),
        "splits_dir": str(Path(args.splits_dir).resolve()),
        "output_dir": str(out_dir.resolve()),
        "targets": split_csv(args.targets),
        "modes": split_csv(args.modes),
        "cohorts": split_csv(args.cohorts),
        "models": models,
        "rows": int(len(df)),
        "feature_count": int(len(feature_cols)),
        "elapsed_seconds": time.time() - start,
    }
    (out_dir / "run_info.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nValidation-selected group summary:")
    print(
        selected[
            [
                "target",
                "cohort",
                "mode",
                "model",
                "test_accuracy",
                "test_balanced_accuracy",
                "test_macro_f1",
                "test_roc_auc",
                "test_n",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved outputs to: {out_dir}")


if __name__ == "__main__":
    main()
