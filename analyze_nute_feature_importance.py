#!/usr/bin/env python3
"""
analyze_nute_feature_importance.py

Light-weight feature explainability for NUtE model (V10/PL1 enhanced, 701 features, extra_trees).
Two approaches:
  1. Feature group importance via mean rank/score per group across folds
  2. Top-20 feature consistency across folds

Outputs: FEATURE_EXPLAINABILITY.md and feature_explainability.json
"""

import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs" / "target_probe" / "nute_level_classification"
FOLD_DIR = (
    BASE_DIR
    / "outputs"
    / "target_probe"
    / "nute_v10_pl1_enhanced_global_selection"
    / "view_v10__plant_1__feature_all"
)

# Feature group definitions (prefix-based)
FEATURE_GROUPS = {
    "color": ["f_rgb_", "f_hsv_", "f_lab_", "f_index_", "f_color_"],
    "shape": [
        "f_area_",
        "f_bbox_",
        "f_extent",
        "f_perimeter",
        "f_circularity",
        "f_solidity",
        "f_contour",
    ],
    "texture": [
        "f_gray_",
        "f_laplacian_",
        "f_sobel_",
        "f_glcm_",
        "f_lbp_",
        "f_gabor_",
        "f_edge_",
    ],
    "spatial": ["f_seg", "f_grad_"],
}


def classify_feature(name):
    for group, prefixes in FEATURE_GROUPS.items():
        for p in prefixes:
            if name.startswith(p):
                return group
    return "other"


def load_fold_importance(fold_num):
    path = FOLD_DIR / f"fold_{fold_num}" / "feature_importance.csv"
    if path.exists():
        df = pd.read_csv(path)
        if "feature" not in df.columns or "importance" not in df.columns:
            df.columns = ["feature", "importance"]
        return df
    return None


def build_fold5_importance_from_model():
    """Fold 5 uses SelectKBest(80) + BayesianRidge -- no feature_importances_.
    Use SelectKBest F-regression scores as a proxy, normalized to sum=1."""
    import joblib

    bundle_path = FOLD_DIR / "fold_5" / "model_bundle.joblib"
    bundle = joblib.load(bundle_path)
    pipe = bundle["model"]
    feature_cols = bundle["feature_cols"]

    select = pipe.named_steps["select"]
    scores = select.scores_
    selected = select.get_support(indices=True)

    full_scores = np.zeros(len(feature_cols))
    for idx, score in zip(selected, scores):
        full_scores[idx] = score

    total = full_scores.sum()
    if total > 0:
        full_scores = full_scores / total

    return pd.DataFrame({"feature": feature_cols, "importance": full_scores})


def get_rank(df, feature_name):
    sorted_df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    match = sorted_df[sorted_df["feature"] == feature_name]
    if len(match) == 0:
        return len(df)
    return match.index[0] + 1


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # -----------------------------------------------------------------------
    # Load feature importance from all 5 folds
    # -----------------------------------------------------------------------
    print("Loading fold feature importances...")
    fold_importances = {}
    for fold in range(1, 6):
        df = load_fold_importance(fold)
        if df is not None:
            fold_importances[fold] = df
            print(f"  Fold {fold}: loaded CSV ({len(df)} features)")
        else:
            df = build_fold5_importance_from_model()
            fold_importances[fold] = df
            print(f"  Fold {fold}: built from SelectKBest scores ({len(df)} features)")

    # -----------------------------------------------------------------------
    # Approach 1: Feature group importance
    # -----------------------------------------------------------------------
    print("\n=== Approach 1: Feature group importance ===")

    group_data = defaultdict(lambda: {"scores": [], "ranks": [], "count": 0})

    for fold, df in fold_importances.items():
        for _, row in df.iterrows():
            g = classify_feature(row["feature"])
            rank = get_rank(df, row["feature"])
            group_data[g]["scores"].append(row["importance"])
            group_data[g]["ranks"].append(rank)
            group_data[g]["count"] += 1

    group_summary = []
    for g, data in group_data.items():
        group_summary.append({
            "group": g,
            "feature_count": data["count"] // 5,
            "mean_importance": float(np.mean(data["scores"])),
            "mean_rank": float(np.mean(data["ranks"])),
            "median_rank": float(np.median(data["ranks"])),
            "std_importance": float(np.std(data["scores"])),
            "std_rank": float(np.std(data["ranks"])),
        })

    group_summary.sort(key=lambda x: x["mean_rank"])

    print(f"{'Group':<15} {'Count':<7} {'Mean Rank':<12} {'Median Rank':<14} {'Mean Importance':<18}")
    print("=" * 66)
    for g in group_summary:
        print(f"{g['group']:<15} {g['feature_count']:<7} "
              f"{g['mean_rank']:<12.1f} {g['median_rank']:<14.1f} "
              f"{g['mean_importance']:<18.6f}")

    # -----------------------------------------------------------------------
    # Approach 2: Top-20 feature consistency
    # -----------------------------------------------------------------------
    print("\n=== Approach 2: Top-20 consistency across folds ===")

    top20_per_fold = {}
    for fold in range(1, 6):
        df = fold_importances[fold].sort_values("importance", ascending=False).head(20)
        top20_per_fold[fold] = set(df["feature"])
        top1 = df.iloc[0]
        print(f"  Fold {fold} top-1: {top1['feature']} ({top1['importance']:.6f})")

    feature_fold_count = defaultdict(int)
    for fold, features in top20_per_fold.items():
        for feat in features:
            feature_fold_count[feat] += 1

    consistent = {f: c for f, c in feature_fold_count.items() if c >= 3}

    print(f"\nFeatures in top-20 of >=3 folds: {len(consistent)}")
    for feat, count in sorted(consistent.items(), key=lambda x: -x[1]):
        ranks = [get_rank(fold_importances[f], feat) for f in range(1, 6)]
        imps = [fold_importances[f].loc[fold_importances[f]["feature"] == feat, "importance"].values[0]
                for f in range(1, 6)]
        print(f"  {feat:<55} folds={count}  mean_rank={np.mean(ranks):.1f}  mean_imp={np.mean(imps):.6f}")

    # -----------------------------------------------------------------------
    # Build JSON results
    # -----------------------------------------------------------------------
    consistent_sorted = sorted(consistent.items(), key=lambda x: -x[1])
    results = {
        "approach1_feature_group_importance": [
            {
                "group": g["group"],
                "feature_count_per_fold": g["feature_count"],
                "mean_importance_score": round(g["mean_importance"], 6),
                "mean_rank": round(g["mean_rank"], 1),
                "median_rank": round(g["median_rank"], 1),
                "std_rank": round(g["std_rank"], 1),
            }
            for g in group_summary
        ],
        "approach2_top20_consistency": {
            "threshold_folds": 3,
            "total_consistent_features": len(consistent),
            "features": [
                {
                    "name": feat,
                    "fold_count": count,
                    "mean_rank": round(float(np.mean(
                        [get_rank(fold_importances[f], feat) for f in range(1, 6)]
                    )), 1),
                    "group": classify_feature(feat),
                }
                for feat, count in consistent_sorted
            ],
        },
    }

    json_path = OUTPUT_DIR / "feature_explainability.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON saved to {json_path}")

    # -----------------------------------------------------------------------
    # Write markdown report
    # -----------------------------------------------------------------------
    md = []
    md.append("# NUtE Feature Explainability Analysis")
    md.append("")
    md.append("**Model:** ExtraTrees / RandomForest + BayesianRidge (select80) | "
              "**Features:** 701 enhanced (V10/PL1)")
    md.append("")
    md.append("Two approaches: (1) feature group importance via mean rank across folds, "
              "(2) top-20 feature consistency across 5-fold CV.")
    md.append("")

    md.append("## Approach 1: Feature Group Importance")
    md.append("")
    md.append("| Group | Feature Count | Mean Rank | Median Rank | Mean Importance | Std Rank |")
    md.append("|-------|--------------|-----------|-------------|----------------|----------|")
    for g in group_summary:
        md.append(f"| {g['group']} | {g['feature_count']} | "
                  f"{g['mean_rank']:.1f} | {g['median_rank']:.1f} | "
                  f"{g['mean_importance']:.6f} | {g['std_rank']:.1f} |")
    md.append("")
    best = group_summary[0]
    md.append(f"**Finding:** The **{best['group']}** feature group has the lowest mean rank "
              f"({best['mean_rank']:.1f}), indicating strongest contribution to NUtE predictions.")
    md.append("")

    md.append("## Approach 2: Top-20 Feature Consistency Across Folds")
    md.append("")
    md.append(f"**{len(consistent)} features** appear in the top-20 of at least 3 folds:")
    md.append("")
    if consistent:
        md.append("| Feature | Fold Count | Mean Rank | Mean Importance | Group |")
        md.append("|---------|-----------|-----------|----------------|-------|")
        for feat, count in consistent_sorted:
            ranks = [get_rank(fold_importances[f], feat) for f in range(1, 6)]
            imps = [fold_importances[f].loc[fold_importances[f]["feature"] == feat, "importance"].values[0]
                    for f in range(1, 6)]
            md.append(f"| {feat} | {count} | {np.mean(ranks):.1f} | "
                      f"{np.mean(imps):.6f} | {classify_feature(feat)} |")
    md.append("")

    md.append("## Top Features Per Fold")
    md.append("")
    for fold in range(1, 6):
        df = fold_importances[fold].sort_values("importance", ascending=False).head(10)
        model_str = "ExtraTrees" if fold in (1, 2, 4) else "RandomForest" if fold == 3 else "SelectKBest+BayesianRidge"
        md.append(f"### Fold {fold} ({model_str}) Top-10")
        md.append("")
        md.append("| Rank | Feature | Importance | Group |")
        md.append("|------|---------|-----------|-------|")
        for rank, (_, row) in enumerate(df.iterrows(), 1):
            md.append(f"| {rank} | {row['feature']} | {row['importance']:.6f} | "
                      f"{classify_feature(row['feature'])} |")
        md.append("")

    md.append("## Methodology Notes")
    md.append("")
    md.append("- Folds 1, 2, 4 used ExtraTreesRegressor; Fold 3 used RandomForestRegressor; "
              "Fold 5 used SelectKBest(80) + BayesianRidge (no native feature_importances_).")
    md.append("- For folds 1-4: importances from the tree model's `feature_importances_` attribute.")
    md.append("- For fold 5: importance is proxied by SelectKBest F-regression scores, normalized to sum=1.")
    md.append("- Rank-based comparisons across groups are robust to the different model types.")

    md_path = OUTPUT_DIR / "FEATURE_EXPLAINABILITY.md"
    with open(md_path, "w") as f:
        f.write("\n".join(md))
    print(f"Markdown saved to {md_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
