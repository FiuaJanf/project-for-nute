"""Print a compact data-matching report."""

from __future__ import annotations

import argparse

from .metadata import build_metadata, find_phenotype_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    args = parser.parse_args()

    phenotype_file = args.phenotype_file or find_phenotype_file(args.image_root)
    metadata, target_col = build_metadata(args.image_root, phenotype_file, args.target)
    print(f"phenotype_file: {phenotype_file}")
    print(f"target_column: {target_col}")
    print(f"matched_rows: {len(metadata)}")
    print(f"groups_plot_rep_n: {metadata['group_plot_rep_n'].nunique()}")
    print(
        "target_range: "
        f"{metadata['target'].min():.4f} - {metadata['target'].max():.4f}, "
        f"mean={metadata['target'].mean():.4f}"
    )
    if "variety" in metadata.columns:
        print(f"varieties: {metadata['variety'].nunique()}")
    for col in ["nitrogen", "view", "rep", "plant"]:
        if col in metadata.columns:
            print(f"\n{col}:")
            print(metadata[col].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
