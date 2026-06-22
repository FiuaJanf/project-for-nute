"""Run group-level aggregate experiments across fixed fold CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from .train_group_aggregate import run as run_group_aggregate
from .train_ml import FEATURE_SETS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--splits-dir", default="outputs/splits/leaf_nitrogen_concentration_75_15_10")
    parser.add_argument("--output-root", default="outputs/group_aggregate_five_fold")
    parser.add_argument("--feature-cache-dir", default="outputs/experiments/leaf_nitrogen_concentration/_feature_cache")
    parser.add_argument("--views", nargs="+", default=["R1", "R3", "V5", "V10"])
    parser.add_argument("--plants", nargs="+", default=["1", "2"])
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def run(args: argparse.Namespace) -> pd.DataFrame:
    output_root = Path(args.output_root)
    experiment_root = output_root / f"feature_{args.feature_set}"
    experiment_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for fold in range(1, args.n_folds + 1):
        split_csv = Path(args.splits_dir) / f"fold_{fold}.csv"
        if not split_csv.exists():
            raise FileNotFoundError(f"Missing split file: {split_csv}")
        output_dir = experiment_root / f"fold_{fold}"
        print("\n" + "=" * 78)
        print(f"Running group aggregate fold {fold}: feature_set={args.feature_set}")
        print("=" * 78)
        summary = run_group_aggregate(
            SimpleNamespace(
                image_root=args.image_root,
                phenotype_file=args.phenotype_file,
                target=args.target,
                output_dir=str(output_dir),
                feature_cache_dir=args.feature_cache_dir,
                views=args.views,
                plants=args.plants,
                feature_set=args.feature_set,
                split_csv=str(split_csv),
                fold_id=f"fold_{fold}",
                force_features=args.force_features,
                fast=args.fast,
                seed=args.seed,
            )
        )
        rows.append(
            {
                "fold": fold,
                "feature_set": args.feature_set,
                "output_dir": str(output_dir),
                "best_model": summary["best_model"],
                "val_rmse": summary["best_val_rmse"],
                "mae": summary["best_test_mae"],
                "rmse": summary["best_test_rmse"],
                "r2": summary["best_test_r2"],
                "rows": summary["rows"],
                "features": summary["features"],
            }
        )

    result = pd.DataFrame(rows)
    summary_path = experiment_root / "five_fold_summary.csv"
    result.to_csv(summary_path, index=False, encoding="utf-8-sig")
    aggregate = result[["mae", "rmse", "r2"]].agg(["mean", "std"]).reset_index()
    aggregate = aggregate.rename(columns={"index": "stat"})
    aggregate_path = experiment_root / "five_fold_aggregate.csv"
    aggregate.to_csv(aggregate_path, index=False, encoding="utf-8-sig")

    print("\nGroup aggregate five-fold summary:")
    print(result.to_string(index=False))
    print("\nAggregate:")
    print(aggregate.to_string(index=False))
    print(f"\nSaved summary: {summary_path}")
    print(f"Saved aggregate: {aggregate_path}")
    return result


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
