"""Run a model across precomputed train/val/test fold CSVs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .run_experiments import slugify
from .train_ml import FEATURE_SETS
from .train_ml import run as run_train_ml


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument(
        "--splits-dir",
        default="outputs/splits/leaf_nitrogen_concentration_75_15_10",
    )
    parser.add_argument("--output-root", default="outputs/five_fold")
    parser.add_argument("--view", default="R1")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--features-csv", default=None)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--feature-selection",
        choices=["none", "mi", "rf_importance"],
        default="none",
        help="Optional feature selection fitted inside each fold on train only.",
    )
    parser.add_argument("--mi-threshold", type=float, default=0.01)
    parser.add_argument("--mi-min-features", type=int, default=20)
    parser.add_argument("--rf-selection-threshold", default="median")
    parser.add_argument(
        "--include-stacking",
        action="store_true",
        help="Include experimental sklearn stacking candidate.",
    )
    parser.add_argument(
        "--include-calibration",
        action="store_true",
        help="Include validation-calibrated linear correction candidates.",
    )
    return parser


def make_train_args(args: argparse.Namespace, fold: int, output_dir: Path) -> SimpleNamespace:
    split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
    if not split_csv.exists():
        raise FileNotFoundError(f"Missing split file: {split_csv}")

    features_csv = args.features_csv
    if features_csv is None:
        cache_dir = Path(args.output_root) / "_feature_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        features_csv = str(
            cache_dir
            / f"features__view_{slugify(args.view)}__plant_{slugify(args.plant)}__seed_{args.seed}.csv"
        )

    return SimpleNamespace(
        image_root=args.image_root,
        phenotype_file=args.phenotype_file,
        target=args.target,
        output_dir=str(output_dir),
        metadata_csv=None,
        features_csv=features_csv,
        view=args.view,
        plant=args.plant,
        limit=0,
        force_features=args.force_features and not Path(features_csv).exists(),
        feature_set=args.feature_set,
        split="group",
        group_col="group_plot_rep_n",
        split_csv=str(split_csv),
        fold_id=f"fold_{fold}",
        test_size=0.2,
        seed=args.seed,
        fast=args.fast,
        feature_selection=args.feature_selection,
        mi_threshold=args.mi_threshold,
        mi_min_features=args.mi_min_features,
        rf_selection_threshold=args.rf_selection_threshold,
        include_stacking=args.include_stacking,
        include_calibration=args.include_calibration,
    )


def collect_selected_test_metric(output_dir: Path, selected_model: str | None) -> dict[str, object]:
    """Return test metrics for the model selected by validation RMSE.

    This is intentionally different from "best test metric": the test set must stay
    untouched for model selection, so five-fold summaries report the validation-chosen
    model's held-out test result.
    """
    metrics_path = output_dir / "metrics.csv"
    if not metrics_path.exists():
        return {"status": "missing_metrics"}
    if not selected_model:
        return {"status": "missing_selected_model"}

    metrics = pd.read_csv(metrics_path)
    selected_test = metrics[
        (metrics["model"].astype(str) == str(selected_model))
        & (metrics["split"].astype(str) == "test")
    ].copy()
    if selected_test.empty:
        return {"status": "missing_selected_test_metrics"}

    row = selected_test.iloc[0].to_dict()
    return {"status": "ok", **row}


def summarize_models(experiment_root: Path) -> tuple[pd.DataFrame | None, dict[str, object] | None]:
    """Summarize every candidate across folds and select one model by validation RMSE."""
    rows: list[pd.DataFrame] = []
    for fold_dir in sorted(experiment_root.glob("fold_*")):
        metrics_path = fold_dir / "metrics.csv"
        if not metrics_path.exists():
            continue
        metrics = pd.read_csv(metrics_path)
        if metrics.empty:
            continue
        metrics["fold"] = fold_dir.name
        rows.append(metrics)
    if not rows:
        return None, None

    metrics = pd.concat(rows, ignore_index=True)
    records: list[dict[str, object]] = []
    for model, sub in metrics.groupby("model"):
        val = sub[sub["split"].astype(str) == "val"][["mae", "rmse", "r2"]].apply(pd.to_numeric, errors="coerce")
        test = sub[sub["split"].astype(str) == "test"][["mae", "rmse", "r2"]].apply(pd.to_numeric, errors="coerce")
        if val.empty or test.empty:
            continue
        records.append(
            {
                "model": model,
                "folds": int(test.shape[0]),
                "val_mae": float(val["mae"].mean()),
                "val_rmse": float(val["rmse"].mean()),
                "val_r2": float(val["r2"].mean()),
                "test_mae": float(test["mae"].mean()),
                "test_rmse": float(test["rmse"].mean()),
                "test_r2": float(test["r2"].mean()),
                "test_mae_std": float(test["mae"].std(ddof=1)) if len(test) > 1 else 0.0,
                "test_rmse_std": float(test["rmse"].std(ddof=1)) if len(test) > 1 else 0.0,
                "test_r2_std": float(test["r2"].std(ddof=1)) if len(test) > 1 else 0.0,
            }
        )
    if not records:
        return None, None

    summary = pd.DataFrame(records).sort_values(["val_rmse", "test_rmse"], ascending=True)
    best = summary.iloc[0].to_dict()
    selection = {
        "selection_rule": "single_model_by_mean_validation_rmse_across_folds",
        "note": (
            "This is useful when choosing one deployable algorithm family. "
            "The model is selected by validation RMSE only; test metrics are reported after selection."
        ),
        "best_by_validation": best,
    }
    return summary, selection


def run(args: argparse.Namespace) -> pd.DataFrame:
    output_root = Path(args.output_root)
    experiment_root = (
        output_root
        / f"view_{slugify(args.view)}__plant_{slugify(args.plant)}__feature_{slugify(args.feature_set)}"
    )
    experiment_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in range(1, args.n_folds + 1):
        output_dir = experiment_root / f"fold_{fold}"
        print("\n" + "=" * 78)
        print(f"Running fold {fold}: view={args.view}, plant={args.plant}, feature_set={args.feature_set}")
        print("=" * 78)
        run_summary = run_train_ml(make_train_args(args, fold, output_dir))
        metric = collect_selected_test_metric(output_dir, run_summary.get("best_model"))
        rows.append(
            {
                "fold": fold,
                "view": args.view,
                "plant": args.plant,
                "feature_set": args.feature_set,
                "output_dir": str(output_dir),
                "trained_rows": run_summary.get("rows"),
                "selected_features": run_summary.get("selected_features"),
                "dropped_features": run_summary.get("dropped_features"),
                "feature_selection": run_summary.get("feature_selection"),
                "best_model_by_val": run_summary.get("best_model"),
                "selection_split": run_summary.get("selection_split"),
                "val_rmse": run_summary.get("best_selection_rmse"),
                **metric,
            }
        )

    summary = pd.DataFrame(rows)
    summary_path = experiment_root / "five_fold_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    numeric = summary[["mae", "rmse", "r2"]].apply(pd.to_numeric, errors="coerce")
    aggregate = numeric.agg(["mean", "std"]).reset_index().rename(columns={"index": "stat"})
    aggregate_path = experiment_root / "five_fold_aggregate.csv"
    aggregate.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    model_summary, global_selection = summarize_models(experiment_root)
    if model_summary is not None:
        model_summary_path = experiment_root / "five_fold_model_summary.csv"
        model_summary.to_csv(model_summary_path, index=False, encoding="utf-8-sig")
    else:
        model_summary_path = None
    if global_selection is not None:
        global_selection_path = experiment_root / "global_validation_selection.json"
        global_selection_path.write_text(
            json.dumps(global_selection, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    else:
        global_selection_path = None

    print("\nFive-fold summary:")
    print(summary.to_string(index=False))
    print("\nAggregate:")
    print(aggregate.to_string(index=False))
    if model_summary is not None:
        print("\nModel-level summary by validation RMSE:")
        print(model_summary.head(12).to_string(index=False))
    if global_selection is not None:
        best = global_selection["best_by_validation"]
        print(
            "\nGlobal validation-selected model: "
            f"{best['model']} | test RMSE={best['test_rmse']:.4f}, R2={best['test_r2']:.4f}"
        )
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved aggregate: {aggregate_path}")
    if model_summary_path:
        print(f"Saved model summary: {model_summary_path}")
    if global_selection_path:
        print(f"Saved global selection: {global_selection_path}")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
