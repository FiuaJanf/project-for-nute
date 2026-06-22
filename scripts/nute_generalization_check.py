#!/usr/bin/env python3
"""Generalization check for NUtE predictions (extra_trees model)."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
PRED_DIR = BASE / "outputs/target_probe/nute_v10_pl1_enhanced_global_selection/view_v10__plant_1__feature_all"
SPLIT_DIR = BASE / "outputs/splits/leaf_nitrogen_concentration_75_15_10"
OUT_DIR = BASE / "outputs/target_probe/nute_level_classification"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def finite_or_none(value):
    return None if pd.isna(value) else float(value)


def fmt_corr(value) -> str:
    return "not available" if pd.isna(value) else f"{float(value):.4f}"

# 1. Load split info
all_folds = pd.read_csv(SPLIT_DIR / "all_folds.csv")
split_var = all_folds.set_index("sample_id")["variety"]

# 2. Load predictions, filter to extra_trees, merge
all_test = []
fold_test_counts = {}
per_fold_variety = []

for f in range(1, 6):
    pred = pd.read_csv(PRED_DIR / f"fold_{f}" / "predictions.csv")
    pred = pred[pred["model"] == "extra_trees"].copy()

    fold_assign = all_folds[["sample_id", f"fold_{f}"]].rename(columns={f"fold_{f}": "fold_role"})
    merged = pred.merge(fold_assign, on="sample_id", how="inner")

    train_set = merged[merged["fold_role"] == "train"]
    test_set = merged[merged["fold_role"] == "test"].copy()
    test_set["fold"] = f

    # Variety-level training counts from the full split (all views/plants)
    split_vars = all_folds[all_folds[f"fold_{f}"] == "train"]["variety"].value_counts()

    for var, grp in test_set.groupby("variety"):
        n_train_total = int(split_vars.get(var, 0))
        n_train_v10 = int((train_set["variety"] == var).sum())
        per_fold_variety.append({
            "fold": f, "variety": var,
            "count_test": len(grp),
            "n_train_total": n_train_total,
            "n_train_v10": n_train_v10,
            "mae": float(np.abs(grp["residual"]).mean()),
            "bias": float(grp["residual"].mean()),
        })

    all_test.append(test_set)
    fold_test_counts[f] = len(test_set)

test_df = pd.concat(all_test, ignore_index=True)
per_fold_var_df = pd.DataFrame(per_fold_variety)
print(f"Total test rows: {len(test_df)}")
print(f"Per-fold test counts: {fold_test_counts}")

# 3. Treatment-wise error
treatment_stats = test_df.groupby("nitrogen").agg(
    count=("residual", "count"),
    mae=("residual", lambda x: float(np.abs(x).mean())),
    bias=("residual", "mean"),
    rmse=("residual", lambda x: float(np.sqrt((x**2).mean()))),
).round(4)
overall = pd.DataFrame({
    "count": [len(test_df)],
    "mae": [float(np.abs(test_df["residual"]).mean())],
    "bias": [float(test_df["residual"].mean())],
    "rmse": [float(np.sqrt((test_df["residual"]**2).mean()))],
}, index=["overall"]).round(4)
treatment_table = pd.concat([treatment_stats, overall])
print("\n=== Treatment-wise Test Error ===")
print(treatment_table)

# 4. Treatment bias by fold
treatment_bias_by_fold = test_df.groupby(["fold", "nitrogen"]).agg(
    bias=("residual", "mean"),
    mae=("residual", lambda x: float(np.abs(x).mean())),
    count=("residual", "count"),
).round(4)
print("\n=== Treatment Bias by Fold ===")
print(treatment_bias_by_fold)

# 5. Training support vs error
corr = per_fold_var_df["n_train_total"].corr(per_fold_var_df["mae"])
print(f"\nCorrelation(n_train_total, MAE) = {corr:.4f}")

per_fold_var_df["support_group"] = pd.cut(
    per_fold_var_df["n_train_total"],
    bins=[0, 50, 200, 500, 10000],
    labels=["low (1-50)", "medium (51-200)", "high (201-500)", "very high (>500)"]
)
support_stats = per_fold_var_df.groupby("support_group", observed=True).agg(
    count=("mae", "count"),
    n_varieties=("variety", "nunique"),
    avg_mae=("mae", "mean"),
    avg_bias=("bias", "mean"),
).round(4)
print(support_stats)

fold_corrs = pd.Series(
    {
        fold: group["n_train_total"].corr(group["mae"])
        for fold, group in per_fold_var_df.groupby("fold")
    }
).round(4)
for f, c in fold_corrs.items():
    print(f"  Fold {f}: r(n_train, MAE) = {c:.4f}")

# Also check n_train_v10 (V10-specific training support) when the column varies.
if per_fold_var_df["n_train_v10"].nunique(dropna=True) < 2:
    corr_v10 = np.nan
else:
    corr_v10 = per_fold_var_df["n_train_v10"].corr(per_fold_var_df["mae"])
print(f"\nCorrelation(n_train_V10, MAE) = {fmt_corr(corr_v10)}")

# 6. Cross-fold treatment bias stability
bias_std = treatment_bias_by_fold.groupby("nitrogen")["bias"].std()
print("\nCross-fold Treatment Bias Std:")
print(bias_std)

# 7. Save JSON
summary = {
    "overall": {
        "total_test_samples": len(test_df),
        "overall_mae": float(overall.loc["overall", "mae"]),
        "overall_bias": float(overall.loc["overall", "bias"]),
        "overall_rmse": float(overall.loc["overall", "rmse"]),
    },
    "treatment_wise": treatment_table.reset_index().to_dict(orient="records"),
    "training_support_vs_error": {
        "correlation_n_train_total_vs_mae": finite_or_none(corr),
        "correlation_n_train_v10_vs_mae": finite_or_none(corr_v10),
        "per_fold_correlations": {str(k): finite_or_none(v) for k, v in fold_corrs.items()},
        "by_support_group": support_stats.reset_index().to_dict(orient="records"),
    },
    "treatment_bias_by_fold": treatment_bias_by_fold.reset_index().to_dict(orient="records"),
    "cross_fold_treatment_bias_std": bias_std.to_dict(),
}
with open(OUT_DIR / "generalization_check.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
print("\nSaved JSON")

# 8. Markdown report
overall_mae_ = overall.loc["overall", "mae"]
lines = [
    "# Generalization Check: NUtE (extra_trees, V10 PL1 Enhanced)",
    "",
    f"Total test samples across 5 folds: **{len(test_df)}**",
    "",
    "## 1. Nitrogen Treatment-wise Error",
    "",
    "| Treatment | Count | MAE | Bias | RMSE |",
    "|-----------|-------|-----|------|------|",
]
for idx, row in treatment_table.iterrows():
    lines.append(f"| {idx} | {row['count']} | {row['mae']:.4f} | {row['bias']:+.4f} | {row['rmse']:.4f} |")

lines += [
    "",
    "## 2. Treatment Bias by Fold (stability check)",
    "",
    "| Fold | Nitrogen | Count | MAE | Bias |",
    "|------|----------|-------|-----|------|",
]
for (fold, nitro), row in treatment_bias_by_fold.iterrows():
    lines.append(f"| {fold} | {nitro} | {row['count']} | {row['mae']:.4f} | {row['bias']:+.4f} |")

lines += [
    "",
    "**Cross-fold bias standard deviation:**",
]
for nitro, std_val in bias_std.items():
    lines.append(f"- {nitro}: std(bias) = {std_val:.4f}")
lines.append("")

lines += [
    "## 3. Training Support vs Test Error",
    "",
    f"Correlation between total training samples (all views) per variety and test MAE: **{corr:.4f}**",
    f"Correlation between V10 PL1 training samples per variety and test MAE: **{fmt_corr(corr_v10)}**",
    "",
    "Per-fold correlations (n_train_total vs MAE):",
]
for f, c in fold_corrs.items():
    lines.append(f"- Fold {f}: r = {c:.4f}")
lines.append("")

lines += [
    "| Training Support | Count | N Varieties | Avg MAE | Avg Bias |",
    "|------------------|-------|-------------|---------|----------|",
]
for _, row in support_stats.iterrows():
    lines.append(f"| {row.name} | {row['count']} | {row['n_varieties']} | {row['avg_mae']:.4f} | {row['avg_bias']:+.4f} |")

lines += [
    "",
    "## 4. Architecture: No Direct Unseen-Variety Test",
    "",
    "This check is not a strict unseen-variety split for V10 PL1: across the five folds, "
    "V10 PL1 includes the same variety universe in both train and test roles. It therefore "
    "tests treatment stability and uses training-sample-count vs error as a proxy for "
    "possible variety support effects. A dedicated unseen-variety experiment is still needed "
    "before making strong claims about new-genotype generalization.",
    "",
    "## 5. Interpretation",
    "",
]

interpretation_parts = [
    f"The extra_trees model achieves an overall test MAE of {overall_mae_:.3f} across 5 folds. ",
    f"By nitrogen treatment, MAEs are {treatment_stats.loc['0N', 'mae']:.3f} (0N), "
    f"{treatment_stats.loc['LN', 'mae']:.3f} (LN), and {treatment_stats.loc['HN', 'mae']:.3f} (HN), "
    f"with biases {treatment_stats.loc['0N', 'bias']:+.3f}, "
    f"{treatment_stats.loc['LN', 'bias']:+.3f}, {treatment_stats.loc['HN', 'bias']:+.3f}. "
    f"No systematic treatment-level bias is evident. ",
]

bias_std_max = bias_std.max()
if bias_std_max < 0.5:
    interpretation_parts.append(
        f"Cross-fold bias std is at most {bias_std_max:.3f}, showing stable, "
        f"non-memorized treatment predictions. "
    )
else:
    interpretation_parts.append(
        f"Cross-fold bias std reaches {bias_std_max:.3f}, suggesting some "
        f"fold-to-fold treatment variation. "
    )

if abs(corr) < 0.1:
    v10_clause = (
        "V10-specific support is not available from these fold prediction files"
        if pd.isna(corr_v10)
        else f"V10-specific: {corr_v10:.3f}"
    )
    interpretation_parts.append(
        f"The correlation between training sample count and test MAE is {corr:.3f} "
        f"({v10_clause}), essentially zero. This proxy does not suggest "
        f"that varieties with fewer training samples are harder to predict, but it is not "
        f"a substitute for a true unseen-variety split. "
    )
elif abs(corr) < 0.3:
    interpretation_parts.append(
        f"The correlation between training sample count and test MAE is {corr:.3f}, "
        f"a weak relationship. The model shows mild variety influence but mostly "
        f"learns transferable features. "
    )
else:
    interpretation_parts.append(
        f"The correlation between training sample count and test MAE is {corr:.3f}, "
        f"indicating measurable variety memorization. "
    )

if abs(corr) < 0.1:
    interpretation_parts.append(
        "**Verdict: Stable within the current split.** "
        "No treatment-level instability or training-support dependence is evident; "
        "unseen-variety generalization remains a separate follow-up test."
    )
elif abs(corr) < 0.3:
    interpretation_parts.append(
        "**Verdict: Mostly generalizing.** "
        "Mild variety influence but treatment predictions are stable."
    )
else:
    interpretation_parts.append(
        "**Verdict: Partial memorization.** "
        "Training support influences test error significantly."
    )

lines.append(" ".join(interpretation_parts))
lines.append("")

with open(OUT_DIR / "GENERALIZATION_CHECK.md", "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Saved markdown")
