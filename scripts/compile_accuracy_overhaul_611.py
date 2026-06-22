"""Compile the 6.11 NUtE accuracy-overhaul outputs into final handoff files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "accuracy_overhaul_611"

BASELINE_ACC = 0.6870967741935484
BASELINE_BAL_ACC = 0.6913247749681446
BASELINE_AUC = 0.7272940074906367
BASELINE_MACRO_F1 = 0.6853630507156925
BASELINE_GAP = 0.066


def fnum(value: Any) -> float | None:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def fmt(value: Any, digits: int = 3) -> str:
    num = fnum(value)
    if num is None:
        return ""
    return f"{num:.{digits}f}"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def metric_from_summary(summary_path: Path) -> dict[str, float]:
    df = read_csv(summary_path)
    if df.empty:
        return {}
    return {str(row["metric"]): float(row["mean"]) for _, row in df.iterrows()}


def row_template(**kwargs: Any) -> dict[str, Any]:
    row = {
        "route_name": "",
        "input_scope": "",
        "feature_set": "",
        "model": "",
        "task_mode": "",
        "validation_metric": "",
        "test_accuracy": "",
        "test_balanced_accuracy": "",
        "test_auc": "",
        "macro_f1": "",
        "train_val_auc_gap": "",
        "leakage_count": "",
        "repeated_mean_accuracy": "",
        "repeated_std_accuracy": "",
        "unseen_variety_accuracy_or_r2_pearson": "",
        "recommended_for_report": "no",
        "note": "",
    }
    row.update(kwargs)
    return row


def add_standard_rows(rows: list[dict[str, Any]], csv_path: Path, family: str, input_scope: str, feature_set: str) -> None:
    df = read_csv(csv_path)
    if df.empty:
        return
    for _, r in df.iterrows():
        rows.append(
            row_template(
                route_name=f"{family}::{r.get('model', '')}",
                input_scope=input_scope,
                feature_set=r.get("feature_source", feature_set),
                model=r.get("model", ""),
                task_mode="median_all",
                validation_metric=f"val_auc={fmt(r.get('val_roc_auc'))}",
                test_accuracy=fmt(r.get("test_accuracy")),
                test_balanced_accuracy=fmt(r.get("test_balanced_accuracy")),
                test_auc=fmt(r.get("test_roc_auc")),
                macro_f1=fmt(r.get("test_macro_f1")),
                train_val_auc_gap=fmt(r.get("train_val_auc_gap")),
                leakage_count=int(r.get("leaking_group_count", 0)),
                note="Validation-selected fixed group split candidate; not accepted without stable repeated/unseen evidence.",
            )
        )


def compile_leaderboard() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    repeated30 = metric_from_summary(OUT / "09_repeated_group_split_baseline_30" / "repeated_group_split_summary.csv")
    unseen_binary = read_csv(OUT / "08_unseen_variety_binary_selective" / "unseen_variety_binary_metric_summary.csv")
    unseen_test = unseen_binary[unseen_binary["split"].eq("test")].iloc[0] if not unseen_binary.empty else {}
    unseen_reg = json.loads((OUT / "07_unseen_variety_regression" / "metrics_summary.json").read_text(encoding="utf-8"))
    unseen_reg_main = unseen_reg["main_model_test_summary"]

    rows.append(
        row_template(
            route_name="formal_baseline_611_v10_pl1_hand701",
            input_scope="single_image V10/PL1",
            feature_set="hand_701 enhanced",
            model="select80_svm_linear_c0p1 high/low; extra_trees continuous demo bundle",
            task_mode="median_all",
            validation_metric="locked formal 6.11 baseline",
            test_accuracy=fmt(BASELINE_ACC),
            test_balanced_accuracy=fmt(BASELINE_BAL_ACC),
            test_auc=fmt(BASELINE_AUC),
            macro_f1=fmt(BASELINE_MACRO_F1),
            train_val_auc_gap=fmt(BASELINE_GAP),
            leakage_count=0,
            repeated_mean_accuracy=fmt(repeated30.get("accuracy")),
            repeated_std_accuracy=fmt(repeated30.get("accuracy"), 0) if False else fmt(
                read_csv(OUT / "09_repeated_group_split_baseline_30" / "repeated_group_split_summary.csv")
                .set_index("metric")
                .loc["accuracy", "std"]
            ),
            unseen_variety_accuracy_or_r2_pearson=(
                f"binary_acc={fmt(unseen_test.get('accuracy_mean'))}; "
                f"binary_auc={fmt(unseen_test.get('auc_mean'))}; "
                f"reg_R2={fmt(unseen_reg_main.get('r2_mean'))}; "
                f"Pearson={fmt(unseen_reg_main.get('pearson_mean'))}"
            ),
            recommended_for_report="yes",
            note="Keep as current formal line; no new route beat it stably.",
        )
    )

    for path in sorted((OUT / "00_input_route_scan_regular").glob("view_*__plant_*/validation_selected_summary.csv")):
        stem = path.parent.name.replace("view_", "")
        view, plant = stem.split("__plant_")
        df = read_csv(path)
        for _, r in df.iterrows():
            rows.append(
                row_template(
                    route_name=f"input_scan_regular_{view}_pl{plant}_{r['mode']}",
                    input_scope=f"single_image {view.upper()}/PL{plant}",
                    feature_set="regular_106_features",
                    model=r["model"],
                    task_mode=r["mode"],
                    validation_metric=f"val_bal_acc={fmt(r.get('val_balanced_accuracy'))}; val_acc={fmt(r.get('val_accuracy'))}",
                    test_accuracy=fmt(r.get("test_accuracy")),
                    test_balanced_accuracy=fmt(r.get("test_balanced_accuracy")),
                    test_auc=fmt(r.get("test_roc_auc")),
                    macro_f1=fmt(r.get("test_macro_f1")),
                    train_val_auc_gap=fmt(r.get("train_val_auc_gap")),
                    leakage_count=0,
                    note="Input route scan on fixed group split; no repeated/unseen validation for this specific route.",
                )
            )

    add_standard_rows(
        rows,
        OUT / "02_long_model_search" / "model_search_summary.csv",
        "long_model_search",
        "single_image V10/PL1",
        "hand_701 enhanced",
    )
    add_standard_rows(
        rows,
        OUT / "01_group_level_longrun" / "group_level_feature_summary.csv",
        "sample_bag_plot_level_feature_aggregation",
        "sample-bag / plot-level multi-image aggregation",
        "all-view/all-plant aggregated features",
    )
    add_standard_rows(
        rows,
        OUT / "03_ensemble" / "ensemble_summary.csv",
        "ensemble_or_regression_fusion",
        "single_image V10/PL1",
        "hand_701 enhanced + prediction fusion",
    )
    add_standard_rows(
        rows,
        OUT / "04_stable_feature_selection" / "feature_selection_summary.csv",
        "stable_feature_selection",
        "single_image V10/PL1",
        "stable selected hand_701 subset",
    )

    image_agg = read_csv(OUT / "01_group_level_longrun" / "image_score_aggregation" / "group_aggregation_summary.csv")
    for _, r in image_agg.iterrows():
        rows.append(
            row_template(
                route_name=f"image_score_aggregation::{r['source']}::{r['feature_set']}::{r['agg_method']}::{r['threshold_policy']}",
                input_scope="sample-bag / plot-level multi-image aggregation" if r["unit"] == "group_level" else "image_level",
                feature_set=r["feature_set"],
                model=str(r["source"]),
                task_mode=f"median_all::{r['agg_method']}::{r['threshold_policy']}",
                validation_metric="fixed aggregation policy",
                test_accuracy=fmt(r.get("accuracy_mean")),
                test_balanced_accuracy=fmt(r.get("balanced_accuracy_mean")),
                test_auc=fmt(r.get("auc_mean")),
                macro_f1=fmt(r.get("macro_f1_mean")),
                leakage_count=0,
                note="Prediction pooling policy; named as sample-bag/plot-level aggregation, not same-plant multi-view.",
            )
        )

    selective = read_csv(OUT / "05_selective_prediction" / "selective_prediction_summary.csv")
    for _, r in selective.iterrows():
        rows.append(
            row_template(
                route_name=f"selective_longrun::{r['source']}::coverage_{int(round(float(r['target_coverage']) * 100))}",
                input_scope="selective prediction fixed group split",
                feature_set="candidate probability scores",
                model=r["source"],
                task_mode=f"selective_prediction_{int(round(float(r['target_coverage']) * 100))}pct",
                validation_metric="coverage threshold chosen from validation confidence",
                test_accuracy=fmt(r.get("accuracy_mean")),
                test_balanced_accuracy=fmt(r.get("balanced_accuracy_mean")),
                test_auc=fmt(r.get("roc_auc_mean")),
                macro_f1=fmt(r.get("macro_f1_mean")),
                leakage_count=0,
                note=f"Coverage={fmt(r.get('coverage_mean'))}, retained_n={fmt(r.get('retained_n_mean'), 1)}; not full-sample replacement.",
            )
        )

    baseline_selective = read_csv(OUT / "10_baseline_selective_prediction" / "selective_prediction_summary.csv")
    for _, r in baseline_selective.iterrows():
        rows.append(
            row_template(
                route_name=f"baseline_selective::coverage_{int(round(float(r['target_coverage']) * 100))}",
                input_scope="selective prediction fixed group split",
                feature_set="formal baseline hand_701 scores",
                model="select80_svm_linear_c0p1",
                task_mode=f"selective_prediction_{int(round(float(r['target_coverage']) * 100))}pct",
                validation_metric="validation-calibrated confidence cutoff",
                test_accuracy=fmt(r.get("accuracy")),
                test_balanced_accuracy=fmt(r.get("balanced_accuracy")),
                test_auc=fmt(r.get("auc")),
                macro_f1=fmt(r.get("macro_f1")),
                leakage_count=0,
                note=f"Coverage={fmt(r.get('actual_coverage'))}, retained_n={fmt(r.get('selected_n'), 1)}; useful as high-confidence mode only.",
            )
        )

    repeated = read_csv(OUT / "06_repeated_validation" / "repeated_group_split_summary.csv")
    for _, r in repeated.iterrows():
        rows.append(
            row_template(
                route_name=f"repeated_group_split::{r['model']}",
                input_scope="repeated leakage-free group split",
                feature_set="hand_701 enhanced",
                model=r["model"],
                task_mode="median_all",
                validation_metric=f"{int(r['repeats'])} repeats",
                test_accuracy=fmt(r.get("accuracy_mean")),
                test_balanced_accuracy=fmt(r.get("balanced_accuracy_mean")),
                test_auc=fmt(r.get("roc_auc_mean")),
                macro_f1=fmt(r.get("macro_f1_mean")),
                train_val_auc_gap=fmt(r.get("train_val_auc_gap_mean")),
                leakage_count=int(r.get("leaking_group_count_max", 0)),
                repeated_mean_accuracy=fmt(r.get("accuracy_mean")),
                repeated_std_accuracy=fmt(r.get("accuracy_std")),
                note="Repeated split stability check; candidate did not beat formal-like baseline.",
            )
        )

    rows.append(
        row_template(
            route_name="repeated_group_split_baseline_30",
            input_scope="repeated leakage-free group split",
            feature_set="hand_701 enhanced",
            model="formal baseline-like select80_svm_linear_c0p1",
            task_mode="median_all",
            validation_metric="30 repeats",
            test_accuracy=fmt(repeated30.get("accuracy")),
            test_balanced_accuracy=fmt(repeated30.get("balanced_accuracy")),
            test_auc=fmt(repeated30.get("auc")),
            macro_f1=fmt(repeated30.get("macro_f1")),
            leakage_count=0,
            repeated_mean_accuracy=fmt(repeated30.get("accuracy")),
            repeated_std_accuracy=fmt(
                read_csv(OUT / "09_repeated_group_split_baseline_30" / "repeated_group_split_summary.csv")
                .set_index("metric")
                .loc["accuracy", "std"]
            ),
            note="Baseline stability reference.",
        )
    )

    rows.append(
        row_template(
            route_name="unseen_variety_regression_extra_trees",
            input_scope="unseen-variety split",
            feature_set="hand_701 enhanced",
            model=unseen_reg_main["model"],
            task_mode="continuous_regression_stress_test",
            validation_metric="10 variety-held-out repeats",
            leakage_count=unseen_reg["max_leakage_overlap"],
            unseen_variety_accuracy_or_r2_pearson=f"R2={fmt(unseen_reg_main['r2_mean'])}; Pearson={fmt(unseen_reg_main['pearson_mean'])}; Spearman={fmt(unseen_reg_main['spearman_mean'])}",
            note="Continuous NUtE stress test remains positive but weak/moderate.",
        )
    )

    rows.append(
        row_template(
            route_name="unseen_variety_binary_full",
            input_scope="unseen-variety split",
            feature_set="hand_701 enhanced",
            model="select80_svm_linear_c0p1",
            task_mode="median_all",
            validation_metric="10 variety-held-out repeats",
            test_accuracy=fmt(unseen_test.get("accuracy_mean")),
            test_balanced_accuracy=fmt(unseen_test.get("balanced_accuracy_mean")),
            test_auc=fmt(unseen_test.get("auc_mean")),
            macro_f1=fmt(unseen_test.get("macro_f1_mean")),
            leakage_count=0,
            unseen_variety_accuracy_or_r2_pearson=f"binary_acc={fmt(unseen_test.get('accuracy_mean'))}; AUC={fmt(unseen_test.get('auc_mean'))}",
            note="Generalization check; does not exceed fixed-split baseline but remains above random.",
        )
    )

    unseen_sel = read_csv(OUT / "08_unseen_variety_binary_selective" / "unseen_variety_selective_summary.csv")
    for _, r in unseen_sel.iterrows():
        rows.append(
            row_template(
                route_name=f"unseen_variety_selective::coverage_{int(round(float(r['target_coverage']) * 100))}",
                input_scope="unseen-variety selective prediction",
                feature_set="hand_701 enhanced",
                model="select80_svm_linear_c0p1",
                task_mode=f"selective_prediction_{int(round(float(r['target_coverage']) * 100))}pct",
                validation_metric="10 variety-held-out repeats",
                test_accuracy=fmt(r.get("accuracy_mean")),
                test_balanced_accuracy=fmt(r.get("balanced_accuracy_mean")),
                test_auc=fmt(r.get("auc_mean")),
                macro_f1=fmt(r.get("macro_f1_mean")),
                leakage_count=0,
                unseen_variety_accuracy_or_r2_pearson=f"binary_acc={fmt(r.get('accuracy_mean'))}; coverage={fmt(r.get('actual_coverage_mean'))}",
                note="High-confidence unseen-variety screening only; coverage must be reported.",
            )
        )

    leaderboard = pd.DataFrame(rows)
    leaderboard.to_csv(OUT / "leaderboard_all_candidates.csv", index=False, encoding="utf-8-sig")
    return leaderboard


def best_value(df: pd.DataFrame, task: str) -> pd.Series:
    sub = df[df["task_mode"].eq(task)].copy()
    sub["acc_num"] = pd.to_numeric(sub["test_accuracy"], errors="coerce")
    return sub.sort_values("acc_num", ascending=False).iloc[0]


def best_contains(df: pd.DataFrame, text: str) -> pd.Series:
    sub = df[df["task_mode"].astype(str).str.contains(text, regex=False)].copy()
    sub["acc_num"] = pd.to_numeric(sub["test_accuracy"], errors="coerce")
    return sub.sort_values("acc_num", ascending=False).iloc[0]


def write_summary(leaderboard: pd.DataFrame) -> None:
    route_count = int(len(leaderboard))
    median_best = best_value(leaderboard, "median_all")
    extreme33 = best_value(leaderboard, "extreme_33")
    extreme25 = best_value(leaderboard, "extreme_25")
    selective_best = best_contains(leaderboard, "selective_prediction")
    repeated30 = metric_from_summary(OUT / "09_repeated_group_split_baseline_30" / "repeated_group_split_summary.csv")
    repeated30_df = read_csv(OUT / "09_repeated_group_split_baseline_30" / "repeated_group_split_summary.csv").set_index("metric")
    unseen_binary = read_csv(OUT / "08_unseen_variety_binary_selective" / "unseen_variety_binary_metric_summary.csv")
    unseen_test = unseen_binary[unseen_binary["split"].eq("test")].iloc[0]
    unseen_reg = json.loads((OUT / "07_unseen_variety_regression" / "metrics_summary.json").read_text(encoding="utf-8"))
    unseen_reg_main = unseen_reg["main_model_test_summary"]

    lines = [
        "# NUtE Accuracy Overhaul Summary (6.11 corrected)",
        "",
        "## Direct Answer",
        "",
        "No new route is stable enough to replace the formal 6.11 baseline in the PPT or demo.",
        "The best fixed-split `median_all` accuracy rose only slightly above baseline, and the repeated/unseen checks do not confirm a robust replacement.",
        "",
        "## Current Baseline",
        "",
        "- Formal route: 6.11-corrected NUtE, V10/PL1 single image, enhanced `hand_701`, fixed group split.",
        "- Continuous demo bundle: `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`.",
        f"- Full-sample high/low baseline: accuracy `{BASELINE_ACC:.3f}`, balanced accuracy `{BASELINE_BAL_ACC:.3f}`, AUC about `{BASELINE_AUC:.3f}`.",
        "- Extreme high/low baseline: accuracy `0.742-0.744`.",
        f"- Repeated 30-split baseline-like check: accuracy `{repeated30['accuracy']:.3f} +/- {repeated30_df.loc['accuracy', 'std']:.3f}`, AUC `{repeated30['auc']:.3f} +/- {repeated30_df.loc['auc', 'std']:.3f}`, leakage `0`.",
        f"- Unseen-variety continuous stress test: R2 `{unseen_reg_main['r2_mean']:.3f}`, Pearson `{unseen_reg_main['pearson_mean']:.3f}`, Spearman `{unseen_reg_main['spearman_mean']:.3f}`, leakage `{unseen_reg['max_leakage_overlap']}`.",
        f"- Unseen-variety binary high/low: accuracy `{unseen_test['accuracy_mean']:.3f} +/- {unseen_test['accuracy_std']:.3f}`, AUC `{unseen_test['auc_mean']:.3f} +/- {unseen_test['auc_std']:.3f}`.",
        "",
        "## Routes Tried",
        "",
        "- Input route scan: R1/R3/V5/V10 with PL1/PL2 using regular feature caches and predeclared classifiers.",
        "- V10/PL1 `hand_701` model search: linear/RBF SVM, logistic, ridge, ExtraTrees, RandomForest, HistGradientBoosting, LightGBM, XGBoost, CatBoost, PCA/logistic.",
        "- Sample-bag / plot-level multi-image aggregation: all-view/all-plant aggregate features and image-score pooling with mean, median, vote fraction, max-confidence, and confidence-weighted pooling.",
        "- Feature route scan: stable top-50/top-100/top-200/top-300 features.",
        "- Fusion routes: soft voting, probability averaging, and regression/classification fusion.",
        "- Selective prediction: fixed-split and unseen-variety high-confidence modes with coverage reported.",
        "- Validation routes: fixed group split, repeated group split, unseen-variety split, leakage checks, train-val AUC gaps, and NUtE distribution checks inherited from the component scripts.",
        "",
        "## Best Fixed-Split Results",
        "",
        f"- Best `median_all`: `{median_best['test_accuracy']}` accuracy from `{median_best['route_name']}` ({median_best['input_scope']}, model `{median_best['model']}`). This exceeds `0.687` by about `{float(median_best['test_accuracy']) - BASELINE_ACC:.3f}`, but lacks stable repeated/unseen confirmation.",
        f"- Best `extreme_33`: `{extreme33['test_accuracy']}` accuracy from `{extreme33['route_name']}`. It is only marginally above the `0.742-0.744` extreme baseline.",
        f"- Best `extreme_25`: `{extreme25['test_accuracy']}` accuracy from `{extreme25['route_name']}`. It is also only marginally above the existing extreme baseline.",
        f"- Best selective mode: `{selective_best['test_accuracy']}` accuracy from `{selective_best['route_name']}`; coverage and retained count must be reported, so it is not a full-sample replacement.",
        "",
        "## Failed Or Non-Replacement Routes",
        "",
        "- Long model search did not beat baseline: the validation-selected random forest reached fixed-split accuracy `0.655` and had train-val AUC gap about `0.309`.",
        "- Group feature aggregation reached fixed-split accuracy `0.690`, but with a large train-val AUC gap about `0.297`; this is not enough to replace baseline.",
        "- Ensemble/regression fusion topped out around accuracy `0.666` on the fixed split.",
        "- Stable selected features did not improve the formal line; the baseline-like SVM on stable features stayed around `0.687`.",
        "- Input route scans found small fixed-split gains such as V10/PL2 `0.694` and V5/PL2 extreme_33 `0.749`, but these were not backed by repeated/unseen validation and should be treated as leads, not headline results.",
        "",
        "## Decision",
        "",
        "- Exceeds baseline accuracy `0.687`? Fixed-split only, yes by a very small margin; stable validation, no.",
        "- Exceeds extreme baseline `0.742-0.744`? Marginally in fixed-split input scans; not proven stable.",
        "- Train-val gap or overfitting? Yes for tree/boosting/group-feature candidates; gaps around `0.22-0.32` are too large for replacement.",
        "- Repeated split stable? Baseline-like signal stays positive but modest; new candidates do not improve it.",
        "- Unseen-variety still valid? Yes, but modest: binary accuracy about `0.674`, continuous R2 about `0.170`.",
        "- Replace PPT main result? No.",
        "- Replace demo model? No.",
        "- New replacement model path: none. Keep `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib` as the default demo/reference model.",
        "",
        "## Files",
        "",
        f"- Leaderboard rows: `{route_count}` in `leaderboard_all_candidates.csv`.",
        "- Model card: `BEST_MODEL_CARD.md`.",
        "- Baseline archive: `outputs/archive_baseline_611_before_accuracy_overhaul/`.",
    ]
    (OUT / "ACCURACY_OVERHAUL_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_model_card() -> None:
    lines = [
        "# Best Model Card: 6.11 NUtE Accuracy Overhaul",
        "",
        "## Status",
        "",
        "No new model is recommended as a replacement.",
        "",
        "## Current Model To Keep",
        "",
        "- Path: `outputs/final_models/nute_611_v10_pl1_extra_trees/model_bundle.joblib`",
        "- Data: `表型数据（6.11）(1).xlsx`",
        "- Split: `outputs/splits/nute_6_11_75_15_10/`",
        "- Route: V10/PL1 single image, enhanced `hand_701`, corrected 6.11 NUtE labels.",
        "- Demo role: NUtE high/low potential screening, not precise numeric NUtE measurement.",
        "",
        "## Training Command For Kept Baseline",
        "",
        "```powershell",
        "python -B train_final_model.py --target NUtE --view V10 --plant 1 --feature-set all --model-name extra_trees --features-csv outputs\\target_probe\\nute_v10_pl1_enhanced_global_selection\\_feature_cache\\features__view_v10__plant_1__seed_42.csv --fast --output-dir outputs\\final_models\\nute_611_v10_pl1_extra_trees",
        "```",
        "",
        "## Why No Replacement Was Promoted",
        "",
        "- Best fixed-split gains were small and not confirmed by repeated group split or unseen-variety checks.",
        "- Several stronger-looking tree/boosting routes had large train-val AUC gaps.",
        "- Selective prediction can improve high-confidence subsets only when coverage is reported; it should not be presented as full-sample accuracy.",
        "",
        "## Demo Recommendation",
        "",
        "Do not replace the current demo default model. No `outputs/final_models/nute_611_accuracy_overhaul_best/` bundle was created.",
    ]
    (OUT / "BEST_MODEL_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    leaderboard = compile_leaderboard()
    write_summary(leaderboard)
    write_model_card()
    print(f"Wrote {len(leaderboard)} leaderboard rows")
    print(OUT / "leaderboard_all_candidates.csv")
    print(OUT / "ACCURACY_OVERHAUL_SUMMARY.md")
    print(OUT / "BEST_MODEL_CARD.md")


if __name__ == "__main__":
    main()
