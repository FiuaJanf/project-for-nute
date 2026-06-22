"""Run and summarize a set of baseline experiments.

This module gives the project a clearer experiment workflow than manually
typing one training command per view.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .metadata import build_metadata
from .train_ml import FEATURE_SETS
from .train_ml import run as run_train_ml


DEFAULT_VIEWS = ["R1", "R3", "V5", "V10"]
DEFAULT_PLANTS = ["1"]


def slugify(value: object) -> str:
    """Make a stable lowercase name for folders and CSV labels."""
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "value"


def target_slug(target_column: str) -> str:
    compact = re.sub(r"[^a-zA-Z0-9]+", "", target_column).lower()
    if "leafnitrogenconcentration" in compact or compact in {"lnc", "leafnconcentration"}:
        return "leaf_nitrogen_concentration"
    if "stemnitrogenconcentration" in compact:
        return "stem_nitrogen_concentration"
    if "grainnitrogenconcentration" in compact:
        return "grain_nitrogen_concentration"
    if "totaln" in compact:
        return "total_n_per_plant"
    if "yield" in compact:
        return "yield"
    if "nute" in compact:
        return "nute"
    if "percent" in compact or compact in {"n", "ncontent"}:
        return "leaf_n_percent"
    return slugify(target_column)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-root", default="outputs/experiments")
    parser.add_argument("--views", nargs="+", default=DEFAULT_VIEWS, help="Example: R1 R3 V5 V10")
    parser.add_argument("--plants", nargs="+", default=DEFAULT_PLANTS, help="Example: 1 2")
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=["all"],
        choices=sorted(FEATURE_SETS),
        help="Run one or more feature ablations.",
    )
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="group_plot_rep_n")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Use a random subset in each experiment.")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print planned experiments without training.")
    return parser


def make_train_args(
    base_args: argparse.Namespace,
    view: str,
    plant: str,
    output_dir: Path,
    feature_cache_dir: Path,
) -> SimpleNamespace:
    cache_name = (
        f"features__view_{slugify(view)}__plant_{slugify(plant)}__"
        f"limit_{base_args.limit or 'all'}__seed_{base_args.seed}.csv"
    )
    features_csv = feature_cache_dir / cache_name
    return SimpleNamespace(
        image_root=base_args.image_root,
        phenotype_file=base_args.phenotype_file,
        target=base_args.target,
        output_dir=str(output_dir),
        metadata_csv=None,
        features_csv=str(features_csv),
        view=view,
        plant=plant,
        feature_set=base_args.feature_set,
        limit=base_args.limit,
        force_features=base_args.force_features and not features_csv.exists(),
        split=base_args.split,
        group_col=base_args.group_col,
        test_size=base_args.test_size,
        seed=base_args.seed,
        fast=base_args.fast,
    )


def collect_best_metric(output_dir: Path) -> dict[str, object]:
    metrics_path = output_dir / "metrics.csv"
    if not metrics_path.exists():
        return {"status": "missing_metrics"}
    metrics = pd.read_csv(metrics_path)
    test_metrics = metrics[metrics["split"] == "test"].copy()
    if test_metrics.empty:
        return {"status": "missing_test_metrics"}
    best = test_metrics.sort_values("rmse").iloc[0].to_dict()
    return {"status": "ok", **best}


def parse_experiment_name(name: str) -> dict[str, object]:
    parts = {}
    for chunk in name.split("__"):
        if "_" not in chunk:
            continue
        key, value = chunk.split("_", 1)
        parts[key] = value
    return {
        "view": parts.get("view", ""),
        "plant": parts.get("plant", ""),
        "split_strategy": parts.get("split", ""),
        "feature_set": parts.get("feature", ""),
        "seed": parts.get("seed", ""),
    }


def collect_experiment_summaries(root: Path, detected_target: str) -> pd.DataFrame:
    rows = []
    for output_dir in sorted(root.iterdir()):
        if not output_dir.is_dir() or not output_dir.name.startswith("view_"):
            continue
        parsed = parse_experiment_name(output_dir.name)
        run_summary_path = output_dir / "run_summary.json"
        run_summary = {}
        if run_summary_path.exists():
            with open(run_summary_path, "r", encoding="utf-8") as f:
                run_summary = json.load(f)
        metric = collect_best_metric(output_dir)
        rows.append(
            {
                "target_column": run_summary.get("target_column", detected_target),
                **parsed,
                "feature_set": parsed.get("feature_set") or run_summary.get("feature_set", ""),
                "group_col": run_summary.get("group_col", ""),
                "output_dir": str(output_dir),
                "trained_rows": run_summary.get("rows", ""),
                "feature_count": run_summary.get("features", ""),
                "best_model_by_summary": run_summary.get("best_model", ""),
                **metric,
            }
        )
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> pd.DataFrame:
    metadata, detected_target = build_metadata(args.image_root, args.phenotype_file, args.target)
    root = Path(args.output_root) / target_slug(detected_target)
    root.mkdir(parents=True, exist_ok=True)
    feature_cache_dir = root / "_feature_cache"
    feature_cache_dir.mkdir(parents=True, exist_ok=True)

    planned = []
    for view in args.views:
        for plant in args.plants:
            for feature_set in args.feature_sets:
                experiment_name = (
                    f"view_{slugify(view)}__plant_{slugify(plant)}__"
                    f"feature_{slugify(feature_set)}__split_{slugify(args.split)}__seed_{args.seed}"
                )
                output_dir = root / experiment_name
                planned.append((view, plant, feature_set, output_dir))

    print(f"Detected target: {detected_target}")
    print(f"Matched rows available: {len(metadata)}")
    print(f"Experiment root: {root}")
    print("\nPlanned experiments:")
    for view, plant, feature_set, output_dir in planned:
        print(f"- view={view}, plant={plant}, feature_set={feature_set}, output={output_dir}")

    rows = []
    if args.dry_run:
        for view, plant, feature_set, output_dir in planned:
            rows.append(
                {
                    "target_column": detected_target,
                    "view": view,
                    "plant": plant,
                    "feature_set": feature_set,
                    "output_dir": str(output_dir),
                    "status": "planned",
                }
            )
        summary = pd.DataFrame(rows)
        summary.to_csv(root / "summary.csv", index=False, encoding="utf-8-sig")
        return summary

    for view, plant, feature_set, output_dir in planned:
        print("\n" + "=" * 78)
        print(f"Running experiment: view={view}, plant={plant}, feature_set={feature_set}")
        print("=" * 78)
        args.feature_set = feature_set
        train_args = make_train_args(args, view, plant, output_dir, feature_cache_dir)
        run_summary = run_train_ml(train_args)
        metric = collect_best_metric(output_dir)
        rows.append(
            {
                "target_column": detected_target,
                "view": view,
                "plant": plant,
                "feature_set": feature_set,
                "split_strategy": args.split,
                "group_col": args.group_col if args.split == "group" else "",
                "seed": args.seed,
                "limit": args.limit,
                "output_dir": str(output_dir),
                "trained_rows": run_summary.get("rows"),
                "feature_count": run_summary.get("features"),
                "best_model_by_summary": run_summary.get("best_model"),
                **metric,
            }
        )

    summary = collect_experiment_summaries(root, detected_target)
    if summary.empty:
        summary = pd.DataFrame(rows)
    summary_path = root / "summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print("\nExperiment summary:")
    if "rmse" in summary.columns:
        print(summary.sort_values("rmse").to_string(index=False))
    else:
        print(summary.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
