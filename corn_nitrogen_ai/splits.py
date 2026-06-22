"""Create leakage-safe train/val/test split files.

The split unit is a group, not an individual image. By default the group is
`group_plot_rep_n`, meaning all images that share the same
plot_id + rep + nitrogen label stay in exactly one split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .metadata import build_metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", default="outputs/splits/leaf_nitrogen_concentration_75_15_10")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--train-ratio", type=float, default=0.75)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.10)
    parser.add_argument("--group-col", default="group_plot_rep_n")
    parser.add_argument(
        "--test-mode",
        choices=["fixed", "per_fold"],
        default="fixed",
        help=(
            "fixed keeps one external test set across all folds; per_fold makes a "
            "separate train/val/test split for every fold."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--view", default="all")
    parser.add_argument("--plant", default="all")
    return parser


def filter_metadata(df: pd.DataFrame, view: str, plant: str) -> pd.DataFrame:
    out = df.copy()
    if view.lower() != "all":
        out = out[out["view"].astype(str).str.upper() == view.upper()]
    if plant.lower() != "all":
        out = out[out["plant"].astype(str) == str(plant)]
    return out.reset_index(drop=True)


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio}+{val_ratio}+{test_ratio}={total}"
        )
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be positive.")


def make_test_indices(
    df: pd.DataFrame,
    group_col: str,
    test_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split off an external test set at group level."""
    groups = df[group_col].astype(str)
    labels = df["nitrogen"].astype(str) if "nitrogen" in df.columns else None
    indices = np.arange(len(df))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    train_val_idx, test_idx = next(splitter.split(indices, labels, groups))
    return np.asarray(train_val_idx), np.asarray(test_idx)


def make_one_split(
    df: pd.DataFrame,
    group_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    fixed_test_idx: np.ndarray | None = None,
) -> pd.Series:
    """Return a split label series with group-level separation."""
    indices = np.arange(len(df))

    if fixed_test_idx is None:
        train_val_idx, test_idx = make_test_indices(df, group_col, test_ratio, seed)
    else:
        test_idx = np.asarray(fixed_test_idx)
        test_mask = np.zeros(len(df), dtype=bool)
        test_mask[test_idx] = True
        train_val_idx = indices[~test_mask]

    remaining = df.iloc[train_val_idx].reset_index()
    remaining_groups = remaining[group_col].astype(str)
    remaining_labels = remaining["nitrogen"].astype(str) if "nitrogen" in remaining.columns else None
    val_fraction_of_remaining = val_ratio / (train_ratio + val_ratio)
    val_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_fraction_of_remaining,
        random_state=seed + 10_000,
    )
    train_pos, val_pos = next(
        val_splitter.split(np.arange(len(remaining)), remaining_labels, remaining_groups)
    )
    train_idx = remaining.iloc[train_pos]["index"].to_numpy()
    val_idx = remaining.iloc[val_pos]["index"].to_numpy()

    split = pd.Series(index=df.index, data="", dtype="object")
    split.iloc[train_idx] = "train"
    split.iloc[val_idx] = "val"
    split.iloc[test_idx] = "test"
    if (split == "").any():
        raise RuntimeError("Some rows were not assigned to a split.")
    return split


def leakage_report(df: pd.DataFrame, split_col: str, group_col: str) -> dict[str, object]:
    group_counts = df.groupby(group_col)[split_col].nunique()
    leaking_groups = group_counts[group_counts > 1]
    counts = df[split_col].value_counts().to_dict()
    group_split_counts = (
        df[[group_col, split_col]]
        .drop_duplicates()
        .groupby(split_col)[group_col]
        .count()
        .to_dict()
    )
    nitrogen_counts = (
        df.groupby([split_col, "nitrogen"]).size().unstack(fill_value=0).to_dict("index")
        if "nitrogen" in df.columns
        else {}
    )
    return {
        "rows": {key: int(value) for key, value in counts.items()},
        "groups": {key: int(value) for key, value in group_split_counts.items()},
        "nitrogen_rows": {
            split: {str(k): int(v) for k, v in values.items()}
            for split, values in nitrogen_counts.items()
        },
        "leaking_group_count": int(len(leaking_groups)),
        "leaking_groups_preview": leaking_groups.index.astype(str).tolist()[:20],
    }


def run(args: argparse.Namespace) -> pd.DataFrame:
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata, target_col = build_metadata(args.image_root, args.phenotype_file, args.target)
    metadata = filter_metadata(metadata, args.view, args.plant)
    if args.group_col not in metadata.columns:
        raise ValueError(f"Group column {args.group_col!r} not found.")
    if metadata.empty:
        raise ValueError("No rows remain after filtering.")

    metadata_path = output_dir / "metadata_for_splitting.csv"
    metadata.to_csv(metadata_path, index=False, encoding="utf-8-sig")

    fixed_test_idx = None
    if args.test_mode == "fixed":
        _, fixed_test_idx = make_test_indices(
            metadata,
            group_col=args.group_col,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )

    all_reports = []
    for fold in range(1, args.n_folds + 1):
        split_col = f"fold_{fold}"
        split_seed = args.seed + fold * 100
        fold_df = metadata.copy()
        fold_df[split_col] = make_one_split(
            metadata,
            group_col=args.group_col,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=split_seed,
            fixed_test_idx=fixed_test_idx,
        )
        fold_path = output_dir / f"fold_{fold}.csv"
        fold_df.to_csv(fold_path, index=False, encoding="utf-8-sig")
        report = leakage_report(fold_df, split_col, args.group_col)
        report.update(
            {
                "fold": fold,
                "split_col": split_col,
                "path": str(fold_path),
                "seed": split_seed,
            }
        )
        all_reports.append(report)

    combined = metadata.copy()
    for fold in range(1, args.n_folds + 1):
        fold_path = output_dir / f"fold_{fold}.csv"
        fold_df = pd.read_csv(fold_path)
        combined[f"fold_{fold}"] = fold_df[f"fold_{fold}"]
    combined_path = output_dir / "all_folds.csv"
    combined.to_csv(combined_path, index=False, encoding="utf-8-sig")

    summary_rows = []
    for report in all_reports:
        row = {
            "fold": report["fold"],
            "path": report["path"],
            "seed": report["seed"],
            "leaking_group_count": report["leaking_group_count"],
        }
        for split in ["train", "val", "test"]:
            row[f"{split}_rows"] = report["rows"].get(split, 0)
            row[f"{split}_groups"] = report["groups"].get(split, 0)
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "split_summary.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    report_path = output_dir / "split_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "target_column": str(target_col),
                "group_col": args.group_col,
                "test_mode": args.test_mode,
                "ratios": {
                    "train": args.train_ratio,
                    "val": args.val_ratio,
                    "test": args.test_ratio,
                },
                "metadata_csv": str(metadata_path),
                "combined_folds_csv": str(combined_path),
                "summary_csv": str(summary_path),
                "folds": all_reports,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Saved metadata: {metadata_path}")
    print(f"Saved combined folds: {combined_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved leakage report: {report_path}")
    print(summary.to_string(index=False))
    if summary["leaking_group_count"].sum() != 0:
        raise RuntimeError("Leakage detected in one or more folds.")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
