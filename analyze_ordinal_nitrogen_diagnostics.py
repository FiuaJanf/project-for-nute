from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)


LABEL_TO_INT = {"low": 0, "medium": 1, "high": 2}
INT_TO_LABEL = {0: "low", 1: "medium", 2: "high"}
CLASS_LABELS = [0, 1, 2]


DEFAULT_MODELS = [
    {
        "label": "old_formal_baseline_5619",
        "kind": "confusion",
        "dir": "outputs/nitrogen_level_classifier/group_ensemble_refit_optimization",
        "model": "weighted_val_top9",
        "note": "Old formal validation-selected baseline; confusion-matrix only.",
    },
    {
        "label": "u_feature_formal_5889",
        "kind": "confusion",
        "dir": "outputs/nitrogen_level_classifier/group_ensemble_refit_unet_t052_unetonly_cwide_accselect_rankacc",
        "model": "hard_all",
        "note": "Strict original validation-selected U-feature model; confusion-matrix only.",
    },
    {
        "label": "fusion_majority_6048",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect",
        "predictions": "predictions_and_strategy_rows.csv",
        "model": "fusion_majority_all",
        "note": "Three-strategy majority vote.",
    },
    {
        "label": "fusion_lowmedium_valauto_6127",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect",
        "predictions": "predictions_and_strategy_rows.csv",
        "model": "fusion_low_to_medium_soft_mean_m1p0",
        "note": "Validation-auto within predeclared low-to-medium soft correction rules.",
    },
    {
        "label": "fusion_lowmedium_bestfixed_6143",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_strategy_fusion_lowmedium_finegrid_kmid2_kcombo_regmeta_accselect",
        "predictions": "predictions_and_strategy_rows.csv",
        "model": "fusion_low_to_medium_soft_mean_m0p85",
        "note": "Current best fixed final algorithm.",
    },
    {
        "label": "regression_cut_valauto_5254",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_regression_to_level_t052_pls_svr_tree_accselect",
        "predictions": "predictions_and_member_rows.csv",
        "model": "weighted_label_val_top9",
        "note": "Continuous regression to nitrogen, then train-threshold cut; validation-selected.",
    },
    {
        "label": "regression_cut_bestobserved_5508",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_regression_to_level_t052_pls_svr_tree_accselect",
        "predictions": "predictions_and_member_rows.csv",
        "model": "weighted_reg_all",
        "note": "Continuous regression to nitrogen, then train-threshold cut; exploratory best observed.",
    },
    {
        "label": "regression_calibrated_valauto_5286",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_regression_to_level_calibrated_t052_pls_svr_tree_mf1select",
        "predictions": "predictions_and_member_rows.csv",
        "model": "calib_macrof1_weighted_reg_val_top7",
        "note": "Continuous regression with validation-calibrated score cutpoints; validation-selected by macro-F1.",
    },
    {
        "label": "regression_calibrated_bestobserved_5540",
        "kind": "predictions",
        "dir": "outputs/nitrogen_level_classifier/group_regression_to_level_calibrated_t052_pls_svr_tree_mf1select",
        "predictions": "predictions_and_member_rows.csv",
        "model": "calib_macrof1_mean_reg_all",
        "note": "Continuous regression with validation-calibrated score cutpoints; exploratory best observed.",
    },
]


def pct(x: float | None) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{100.0 * x:.2f}%"


def as_int_labels(values: pd.Series) -> np.ndarray:
    if values.dtype == object:
        return values.map(LABEL_TO_INT).astype(int).to_numpy()
    return values.astype(float).round().astype(int).to_numpy()


def majority_vote(values: pd.Series) -> int:
    labels = values.astype(float).round().astype(int).to_numpy()
    counts = np.bincount(labels, minlength=3)
    return int(np.flatnonzero(counts == counts.max())[0])


def metric_row(
    *,
    label: str,
    model: str,
    scope: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    note: str,
    effective_n: int | None = None,
    extra: dict[str, float | int | str | None] | None = None,
) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    diff = np.abs(y_true - y_pred)
    n = int(len(y_true))
    errors = int(np.sum(diff > 0))
    adjacent = int(np.sum(diff == 1))
    two_step = int(np.sum(diff == 2))
    acc = float(accuracy_score(y_true, y_pred))
    eff_n = int(effective_n) if effective_n else n
    se = math.sqrt(acc * (1.0 - acc) / eff_n) if eff_n > 0 else float("nan")
    recalls = {}
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    for i, name in INT_TO_LABEL.items():
        denom = cm[i, :].sum()
        recalls[f"recall_{name}"] = float(cm[i, i] / denom) if denom else float("nan")

    row: dict[str, object] = {
        "label": label,
        "model": model,
        "scope": scope,
        "n_rows": n,
        "effective_n_for_ci": eff_n,
        "accuracy": acc,
        "accuracy_se": se,
        "accuracy_ci95_halfwidth": 1.96 * se,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "within_1_accuracy": float(np.mean(diff <= 1)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=CLASS_LABELS, weights="quadratic")),
        "ordinal_mae_class_steps": float(np.mean(diff)),
        "error_count": errors,
        "adjacent_error_count": adjacent,
        "two_step_error_count": two_step,
        "adjacent_share_of_errors": float(adjacent / errors) if errors else 0.0,
        "two_step_share_of_errors": float(two_step / errors) if errors else 0.0,
        "note": note,
        **recalls,
    }
    if extra:
        row.update(extra)
    return row


def build_fold_train_centers(split_dir: Path) -> dict[int, dict[int, float]]:
    centers: dict[int, dict[int, float]] = {}
    for fold in range(1, 6):
        path = split_dir / f"fold_{fold}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        fold_col = f"fold_{fold}"
        train = df[df[fold_col].eq("train")][["group_plot_rep_n", "target"]].drop_duplicates()
        low, high = train["target"].quantile([1.0 / 3.0, 2.0 / 3.0]).to_numpy()
        fold_centers = {
            0: float(train.loc[train["target"] <= low, "target"].median()),
            1: float(train.loc[(train["target"] > low) & (train["target"] <= high), "target"].median()),
            2: float(train.loc[train["target"] > high, "target"].median()),
        }
        centers[fold] = fold_centers
    return centers


def threshold_map(run_dir: Path, model: str) -> dict[int, tuple[float, float]]:
    fold_results = pd.read_csv(run_dir / "fold_results.csv")
    if "model" in fold_results.columns and model in set(fold_results["model"].astype(str)):
        fold_results = fold_results[fold_results["model"].astype(str).eq(model)]
    else:
        fold_results = fold_results.drop_duplicates("fold")
    out: dict[int, tuple[float, float]] = {}
    for row in fold_results.itertuples(index=False):
        out[int(row.fold)] = (float(row.low_threshold), float(row.high_threshold))
    return out


def prediction_extras(df: pd.DataFrame, run_dir: Path, model: str, split_centers: dict[int, dict[int, float]]) -> dict[str, float | int | None]:
    thresholds = threshold_map(run_dir, model)
    work = df.copy()
    lows = []
    highs = []
    pred_centers = []
    for row in work.itertuples(index=False):
        low, high = thresholds[int(row.fold)]
        lows.append(low)
        highs.append(high)
        fold_centers = split_centers.get(int(row.fold), {})
        pred_centers.append(fold_centers.get(int(round(float(row.pred_level))), float("nan")))
    work["low_threshold"] = lows
    work["high_threshold"] = highs
    work["boundary_distance"] = np.minimum(
        np.abs(work["target"].astype(float) - work["low_threshold"]),
        np.abs(work["target"].astype(float) - work["high_threshold"]),
    )
    work["correct"] = work["true_level"].astype(float).round().astype(int).eq(
        work["pred_level"].astype(float).round().astype(int)
    )
    work["pred_train_center"] = pred_centers
    work["continuous_train_center_mae"] = np.abs(work["target"].astype(float) - work["pred_train_center"])

    correct_dist = work.loc[work["correct"], "boundary_distance"]
    wrong_dist = work.loc[~work["correct"], "boundary_distance"]
    extras: dict[str, float | int | None] = {
        "boundary_distance_correct_median": float(correct_dist.median()) if len(correct_dist) else float("nan"),
        "boundary_distance_wrong_median": float(wrong_dist.median()) if len(wrong_dist) else float("nan"),
        "boundary_distance_correct_mean": float(correct_dist.mean()) if len(correct_dist) else float("nan"),
        "boundary_distance_wrong_mean": float(wrong_dist.mean()) if len(wrong_dist) else float("nan"),
        "boundary_distance_wrong_over_correct_median": float(wrong_dist.median() / correct_dist.median())
        if len(correct_dist) and len(wrong_dist) and correct_dist.median() != 0
        else float("nan"),
        "continuous_train_center_mae": float(work["continuous_train_center_mae"].mean()),
        "mean_low_threshold": float(work["low_threshold"].mean()),
        "mean_high_threshold": float(work["high_threshold"].mean()),
        "mean_medium_band_width": float((work["high_threshold"] - work["low_threshold"]).mean()),
    }
    return extras


def group_majority_rows(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    grouped = (
        df.groupby("group_plot_rep_n", as_index=False)
        .agg(
            true_level=("true_level", "first"),
            pred_level=("pred_level", majority_vote),
            target=("target", "first"),
        )
        .sort_values("group_plot_rep_n")
    )
    return as_int_labels(grouped["true_level"]), as_int_labels(grouped["pred_level"])


def analyze_prediction_spec(spec: dict[str, str], split_centers: dict[int, dict[int, float]]) -> list[dict[str, object]]:
    run_dir = Path(spec["dir"])
    pred_path = run_dir / spec["predictions"]
    pred = pd.read_csv(pred_path)
    model = spec["model"]
    df = pred[pred["model"].astype(str).eq(model)].copy()
    if df.empty:
        raise ValueError(f"No rows for {model} in {pred_path}")
    for col in ["target", "true_level", "pred_level"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["target", "true_level", "pred_level"])
    y_true = as_int_labels(df["true_level"])
    y_pred = as_int_labels(df["pred_level"])
    rows = [
        metric_row(
            label=spec["label"],
            model=model,
            scope="pooled_5fold_rows",
            y_true=y_true,
            y_pred=y_pred,
            note=spec["note"],
            effective_n=126,
            extra=prediction_extras(df, run_dir, model, split_centers),
        )
    ]
    group_true, group_pred = group_majority_rows(df)
    rows.append(
        metric_row(
            label=spec["label"],
            model=model,
            scope="group_majority_126",
            y_true=group_true,
            y_pred=group_pred,
            note=spec["note"],
            effective_n=len(group_true),
        )
    )
    return rows


def analyze_confusion_spec(spec: dict[str, str]) -> list[dict[str, object]]:
    run_dir = Path(spec["dir"])
    cm_path = run_dir / "confusion_matrices.csv"
    cm = pd.read_csv(cm_path)
    model = spec["model"]
    cm = cm[cm["model"].astype(str).eq(model)].copy()
    if cm.empty:
        raise ValueError(f"No confusion rows for {model} in {cm_path}")
    y_true: list[int] = []
    y_pred: list[int] = []
    for row in cm.itertuples(index=False):
        true_level = LABEL_TO_INT[str(row.true_level)]
        pred_level = LABEL_TO_INT[str(row.pred_level)]
        count = int(row.count)
        y_true.extend([true_level] * count)
        y_pred.extend([pred_level] * count)
    return [
        metric_row(
            label=spec["label"],
            model=model,
            scope="pooled_confusion_5fold",
            y_true=np.array(y_true),
            y_pred=np.array(y_pred),
            note=spec["note"],
            effective_n=126,
        )
    ]


def target_distribution(split_dir: Path) -> dict[str, float | int]:
    path = split_dir / "fold_1.csv"
    df = pd.read_csv(path)
    groups = df[["group_plot_rep_n", "target"]].drop_duplicates()
    low, high = groups["target"].quantile([1.0 / 3.0, 2.0 / 3.0]).to_numpy()
    return {
        "groups": int(len(groups)),
        "target_min": float(groups["target"].min()),
        "target_max": float(groups["target"].max()),
        "target_mean": float(groups["target"].mean()),
        "target_median": float(groups["target"].median()),
        "global_low_quantile": float(low),
        "global_high_quantile": float(high),
        "global_medium_band_width": float(high - low),
    }


def write_markdown(summary: pd.DataFrame, target_info: dict[str, float | int], output_path: Path) -> None:
    preferred = summary[
        summary["label"].isin(
            [
                "old_formal_baseline_5619",
                "u_feature_formal_5889",
                "fusion_majority_6048",
                "fusion_lowmedium_valauto_6127",
                "fusion_lowmedium_bestfixed_6143",
                "regression_cut_valauto_5254",
                "regression_cut_bestobserved_5508",
                "regression_calibrated_valauto_5286",
                "regression_calibrated_bestobserved_5540",
            ]
        )
        & summary["scope"].isin(["pooled_confusion_5fold", "pooled_5fold_rows"])
    ].copy()
    preferred = preferred.sort_values("accuracy", ascending=False)

    lines = [
        "# Ordinal Nitrogen Diagnostics",
        "",
        "This report is computed from cached predictions/confusion matrices. The five folds reuse the same 126 held-out groups, so 630 pooled rows are correlated; CI columns use effective_n=126.",
        "",
        "## Target Distribution",
        "",
        f"- Groups: `{target_info['groups']}`",
        f"- Target range: `{target_info['target_min']:.3f}` to `{target_info['target_max']:.3f}`",
        f"- Mean / median: `{target_info['target_mean']:.3f}` / `{target_info['target_median']:.3f}`",
        f"- Approx global tertile thresholds: `{target_info['global_low_quantile']:.3f}`, `{target_info['global_high_quantile']:.3f}`",
        f"- Medium-band width: `{target_info['global_medium_band_width']:.3f}`",
        "",
        "## Main Pooled Metrics",
        "",
        "| Label | Accuracy | Macro-F1 | Within-1 | QWK | Ordinal MAE | Adjacent error share | 95% CI half-width |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in preferred.itertuples(index=False):
        lines.append(
            "| "
            f"{row.label} | {pct(row.accuracy)} | {pct(row.macro_f1)} | {pct(row.within_1_accuracy)} | "
            f"{row.quadratic_weighted_kappa:.3f} | {row.ordinal_mae_class_steps:.3f} | "
            f"{pct(row.adjacent_share_of_errors)} | +/-{pct(row.accuracy_ci95_halfwidth)} |"
        )

    boundary = summary[
        summary["scope"].eq("pooled_5fold_rows")
        & summary["boundary_distance_wrong_median"].notna()
        & summary["label"].isin(
            [
                "fusion_majority_6048",
                "fusion_lowmedium_valauto_6127",
                "fusion_lowmedium_bestfixed_6143",
                "regression_cut_valauto_5254",
                "regression_cut_bestobserved_5508",
                "regression_calibrated_valauto_5286",
                "regression_calibrated_bestobserved_5540",
            ]
        )
    ].copy()
    lines += [
        "",
        "## Boundary Diagnostics",
        "",
        "| Label | Wrong median distance | Correct median distance | Wrong/Correct | Train-center MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in boundary.itertuples(index=False):
        lines.append(
            "| "
            f"{row.label} | {row.boundary_distance_wrong_median:.4f} | "
            f"{row.boundary_distance_correct_median:.4f} | "
            f"{row.boundary_distance_wrong_over_correct_median:.3f} | "
            f"{row.continuous_train_center_mae:.4f} |"
        )

    group_rows = summary[summary["scope"].eq("group_majority_126")].copy().sort_values("accuracy", ascending=False)
    lines += [
        "",
        "## Group-Majority 126-Group Metrics",
        "",
        "| Label | Accuracy | Macro-F1 | Within-1 | QWK | Ordinal MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in group_rows.itertuples(index=False):
        lines.append(
            "| "
            f"{row.label} | {pct(row.accuracy)} | {pct(row.macro_f1)} | "
            f"{pct(row.within_1_accuracy)} | {row.quadratic_weighted_kappa:.3f} | "
            f"{row.ordinal_mae_class_steps:.3f} |"
        )

    lines += [
        "",
        "## Interpretation Notes",
        "",
        "- The best fixed fusion still has a wide accuracy CI because the independent test unit is 126 groups, not 630 pooled fold rows.",
        "- Within-1 accuracy and QWK are better suited than nominal accuracy for this ordinal task.",
        "- Regression-to-cut, validation-calibrated regression thresholds, and PLS-style variants were tested in the current workspace, but did not beat the classification/fusion route on nominal accuracy.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/nitrogen_level_classifier/ordinal_diagnostics")
    parser.add_argument("--split-dir", default="outputs/splits/leaf_nitrogen_concentration_75_15_10")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split_dir = Path(args.split_dir)
    split_centers = build_fold_train_centers(split_dir)

    rows: list[dict[str, object]] = []
    for spec in DEFAULT_MODELS:
        if spec["kind"] == "predictions":
            rows.extend(analyze_prediction_spec(spec, split_centers))
        elif spec["kind"] == "confusion":
            rows.extend(analyze_confusion_spec(spec))
        else:
            raise ValueError(f"Unknown spec kind: {spec['kind']}")

    summary = pd.DataFrame(rows)
    target_info = target_distribution(split_dir)
    summary_csv = output_dir / "ordinal_diagnostics_summary.csv"
    summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    target_csv = output_dir / "target_distribution_summary.csv"
    pd.DataFrame([target_info]).to_csv(target_csv, index=False, encoding="utf-8-sig")
    write_markdown(summary, target_info, output_dir / "ORDINAL_DIAGNOSTICS.md")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {target_csv}")
    print(f"Wrote {output_dir / 'ORDINAL_DIAGNOSTICS.md'}")


if __name__ == "__main__":
    main()
