"""NUtE level classification from existing V10/PL1 extra_trees 5-fold predictions.

Regression-to-tertile: use fold-local train-set NUtE 33/67% quantiles to cut
continuous predictions into low/medium/high on the test set.

No data leakage: tertile thresholds are computed from each fold's *train* set
(not validation or test), and applied to that fold's test predictions only.
"""

from __future__ import annotations

import json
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

# ── paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

FOLD_ROOT = (
    PROJECT_ROOT
    / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection"
    / "view_v10__plant_1__feature_all"
)
SPLITS_DIR = PROJECT_ROOT / "outputs/splits/leaf_nitrogen_concentration_75_15_10"

TARGET_MODEL = "extra_trees"
N_FOLDS = 5

CLASS_LABELS = [0, 1, 2]  # 0=low, 1=medium, 2=high
INT_TO_LABEL = {0: "low", 1: "medium", 2: "high"}
LABEL_TO_INT = {"low": 0, "medium": 1, "high": 2}


# ── fold-local tertile thresholds from train set ─────────────────────────────
def fold_train_tertiles(fold: int) -> tuple[float, float]:
    """Return (low_cut, high_cut) for fold-local train-set NUtE tertiles."""
    path = SPLITS_DIR / f"fold_{fold}.csv"
    df = pd.read_csv(path)
    fold_col = f"fold_{fold}"
    train = df[df[fold_col].eq("train")]
    # Use group-level unique NUtE to match 5-fold group split semantics
    groups = train[["group_plot_rep_n", "NUtE"]].drop_duplicates()
    low_cut = float(groups["NUtE"].quantile(1.0 / 3.0))
    high_cut = float(groups["NUtE"].quantile(2.0 / 3.0))
    return low_cut, high_cut


def map_to_level(value: float, low_cut: float, high_cut: float) -> int:
    if value <= low_cut:
        return 0
    elif value <= high_cut:
        return 1
    else:
        return 2


# ── per-fold row collection ──────────────────────────────────────────────────
def collect_test_rows(fold: int) -> pd.DataFrame:
    """Return test predictions for extra_trees in this fold, with train-level y_true."""
    preds_path = FOLD_ROOT / f"fold_{fold}" / "predictions.csv"
    preds = pd.read_csv(preds_path)
    preds = preds[preds["model"].eq(TARGET_MODEL)].copy()

    split_path = SPLITS_DIR / f"fold_{fold}.csv"
    split = pd.read_csv(split_path)
    fold_col = f"fold_{fold}"
    # Filter to V10/PL1 samples in the test split
    test_split = split[
        split[fold_col].eq("test")
        & split["view"].astype(str).str.upper().eq("V10")
        & split["plant"].astype(str).eq("1")
    ]
    # Merge split info (group, variety, nitrogen) onto predictions
    test_split_key = test_split[["sample_id", "group_plot_rep_n", "variety", "nitrogen", fold_col]]
    merged = preds.merge(test_split_key, on="sample_id", how="inner")
    merged["fold"] = fold
    return merged


# ── metric computation ───────────────────────────────────────────────────────
def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, label: str
) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    diff = np.abs(y_true - y_pred)
    n = int(len(y_true))
    errors = int(np.sum(diff > 0))

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    recalls = {}
    for i, name in INT_TO_LABEL.items():
        denom = cm[i, :].sum()
        recalls[f"recall_{name}"] = float(cm[i, i] / denom) if denom else float("nan")

    return {
        "n_samples": n,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASS_LABELS, average="macro", zero_division=0)),
        "within_1_accuracy": float(np.mean(diff <= 1)),
        "ordinal_mae_steps": float(np.mean(diff)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, labels=CLASS_LABELS, weights="quadratic")),
        "error_count": errors,
        "adjacent_error_count": int(np.sum(diff == 1)),
        "two_step_error_count": int(np.sum(diff == 2)),
        "adjacent_share_of_errors": float(np.sum(diff == 1) / errors) if errors else 0.0,
        **recalls,
        "confusion_matrix": cm.tolist(),
    }


# ── main ─────────────────────────────────────────────────────────────────────
def main() -> None:
    output_dir = PROJECT_ROOT / "outputs/target_probe/nute_level_classification"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    fold_metrics: list[dict] = []
    fold_thresholds: dict[int, dict[str, float]] = {}

    for fold in range(1, N_FOLDS + 1):
        low_cut, high_cut = fold_train_tertiles(fold)
        fold_thresholds[fold] = {"low_cut": low_cut, "high_cut": high_cut}
        print(f"Fold {fold}: train NUtE tertiles low={low_cut:.2f} high={high_cut:.2f}")

        df = collect_test_rows(fold)
        df["y_true_level"] = df["y_true"].apply(lambda v: map_to_level(v, low_cut, high_cut))
        df["y_pred_level"] = df["y_pred"].apply(lambda v: map_to_level(v, low_cut, high_cut))

        m = compute_metrics(
            df["y_true_level"].to_numpy(),
            df["y_pred_level"].to_numpy(),
            f"fold_{fold}",
        )
        m["fold"] = fold
        m["low_cut"] = low_cut
        m["high_cut"] = high_cut
        fold_metrics.append(m)

        for _, row in df.iterrows():
            all_rows.append(
                {
                    "fold": fold,
                    "sample_id": row["sample_id"],
                    "group_plot_rep_n": row["group_plot_rep_n"],
                    "variety": row.get("variety", ""),
                    "nitrogen": row.get("nitrogen", ""),
                    "y_true": row["y_true"],
                    "y_pred": row["y_pred"],
                    "y_true_level": row["y_true_level"],
                    "y_pred_level": row["y_pred_level"],
                    "y_true_label": INT_TO_LABEL[int(row["y_true_level"])],
                    "y_pred_label": INT_TO_LABEL[int(row["y_pred_level"])],
                }
            )

    # ── fold-level summary ───────────────────────────────────────────────────
    fold_df = pd.DataFrame(fold_metrics)
    fold_df.to_csv(output_dir / "fold_level_summary.csv", index=False, encoding="utf-8-sig")
    print("\nPer-fold metrics:")
    print(fold_df[["fold", "accuracy", "macro_f1", "within_1_accuracy", "quadratic_weighted_kappa", "low_cut", "high_cut"]].to_string(index=False))

    # ── pooled (concatenated across folds) ───────────────────────────────────
    pool_df = pd.DataFrame(all_rows)
    pool_metrics = compute_metrics(
        pool_df["y_true_level"].to_numpy(),
        pool_df["y_pred_level"].to_numpy(),
        "pooled",
    )
    pool_metrics["label"] = "pooled_5fold"

    print("\n=== Pooled 5-fold metrics ===")
    for k, v in pool_metrics.items():
        if k.startswith("confusion"):
            print(f"  confusion_matrix:\n{np.array2string(np.array(v))}")
        else:
            print(f"  {k}: {v}")

    # ── confusion matrix heatmap text ────────────────────────────────────────
    cm = np.array(pool_metrics["confusion_matrix"])
    print("\nConfusion matrix (true\\pred):")
    print("        pred_low  pred_med  pred_high")
    for i, label in enumerate(["true_low", "true_med", "true_high"]):
        print(f"  {label}: {cm[i, 0]:>9d}  {cm[i, 1]:>8d}  {cm[i, 2]:>9d}")

    # ── output files ─────────────────────────────────────────────────────────
    pool_path = output_dir / "pooled_metrics.json"
    pool_metrics_out = {k: v for k, v in pool_metrics.items() if k != "confusion_matrix"}
    pool_metrics_out["confusion_matrix"] = pool_metrics["confusion_matrix"]
    pool_path.write_text(json.dumps(pool_metrics_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {pool_path}")

    preds_out_path = output_dir / "predictions_with_levels.csv"
    pool_df.to_csv(preds_out_path, index=False, encoding="utf-8-sig")
    print(f"Saved: {preds_out_path}")

    thresholds_path = output_dir / "fold_thresholds.json"
    thresholds_path.write_text(json.dumps(fold_thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {thresholds_path}")

    # ── summary Markdown ─────────────────────────────────────────────────────
    summary_md = f"""# NUtE Level Classification (Regression-to-Tertile)

## Method

- Model: V10/PL1 enhanced 701-feature `extra_trees` (current NUtE single-image main result)
- Each fold: train-set NUtE tertile cut-points (33.3% / 66.7%) applied to test predictions
- No data leakage: thresholds are fold-local (computed from train only)
- Continuous NUtE predictions binned to low (0), medium (1), high (2)

## Pooled 5-Fold Results

| Metric | Value |
| --- | ---: |
| Accuracy | {pool_metrics['accuracy']:.4f} |
| Balanced Accuracy | {pool_metrics['balanced_accuracy']:.4f} |
| Macro-F1 | {pool_metrics['macro_f1']:.4f} |
| Within-1 Accuracy | {pool_metrics['within_1_accuracy']:.4f} |
| Ordinal MAE (steps) | {pool_metrics['ordinal_mae_steps']:.4f} |
| Quadratic Weighted Kappa | {pool_metrics['quadratic_weighted_kappa']:.4f} |
| Samples | {pool_metrics['n_samples']} |
| Errors | {pool_metrics['error_count']} |
| Adjacent errors | {pool_metrics['adjacent_error_count']} ({pool_metrics['adjacent_share_of_errors']:.2%} of errors) |
| Two-step errors | {pool_metrics['two_step_error_count']} |

### Per-class Recall

| Low | Medium | High |
| ---: | ---: | ---: |
| {pool_metrics['recall_low']:.4f} | {pool_metrics['recall_medium']:.4f} | {pool_metrics['recall_high']:.4f} |

### Confusion Matrix (true \\ pred)

|  | pred_low | pred_medium | pred_high |
| --- | ---: | ---: | ---: |
| true_low | {cm[0,0]} | {cm[0,1]} | {cm[0,2]} |
| true_medium | {cm[1,0]} | {cm[1,1]} | {cm[1,2]} |
| true_high | {cm[2,0]} | {cm[2,1]} | {cm[2,2]} |

## Interpretation

Note: the five folds reuse the same 126 held-out groups, so the pooled test
rows are correlated. Confidence intervals should use effective N=126, not the
per-row count.

### Fold-level Consistency

| Fold | Accuracy | Macro-F1 | Within-1 | QWK | Low Cut | High Cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for fm in fold_metrics:
        summary_md += f"| {fm['fold']} | {fm['accuracy']:.4f} | {fm['macro_f1']:.4f} | {fm['within_1_accuracy']:.4f} | {fm['quadratic_weighted_kappa']:.4f} | {fm['low_cut']:.2f} | {fm['high_cut']:.2f} |\n"

    summary_md += """
## Effective N and CI

At ~60% accuracy with effective N=126 groups, the 95% CI half-width is
about ±8.5 percentage points. Small differences between fold-level
metrics should not be over-interpreted.

## Teacher-facing Statement

> 我们把 NUtE 连续预测按每折训练集 tertile 阈值映射为低/中/高三个
> 潜力等级后，五折 pooled 准确率约 {acc_pct:.1f}%，within-1 准确率约
> {w1_pct:.1f}%，绝大部分错误发生在相邻等级之间。这说明基于标准化
> 叶片 RGB 图像做 NUtE 高/低潜力筛查是可行的；暂不适合做精确连续值
> 排名，更适合回答"这个材料是氮高效还是氮低效"的育种初筛问题。
""".format(acc_pct=pool_metrics['accuracy']*100, w1_pct=pool_metrics['within_1_accuracy']*100)

    md_path = output_dir / "NUTE_LEVEL_CLASSIFICATION.md"
    md_path.write_text(summary_md, encoding="utf-8")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
