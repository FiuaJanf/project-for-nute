"""Build sample metadata by matching image filenames with phenotype labels."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

FILENAME_RE = re.compile(
    r"(?P<year>\d{4})_XY_R(?P<rep>\d+)_(?P<nitrogen>HN|LN|0N)_"
    r"P(?P<plot_id>\d+)_(?P<view>[A-Za-z0-9]+)_PL(?P<plant>\d+)",
    re.IGNORECASE,
)


def _norm_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def _compact_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _column_compact_map(columns: Iterable[object]) -> dict[str, object]:
    return {_compact_name(col): col for col in columns}


def _score_phenotype_file(path: Path, target: str | None = None) -> int:
    try:
        columns = pd.read_excel(path, nrows=0).columns
    except Exception:
        return -1

    compact_map = _column_compact_map(columns)
    compact_cols = set(compact_map)
    required = {"plotid", "rep", "nitrogen"}
    if not required.issubset(compact_cols):
        return -1

    if target:
        target_compact = _compact_name(target)
        if target_compact not in compact_cols:
            return -1

    score = 10 + len(columns)
    if target:
        score += 1000
    if "leafnitrogenconcentration" in compact_cols:
        score += 100
    if "stemnitrogenconcentration" in compact_cols:
        score += 20
    if "grainnitrogenconcentration" in compact_cols:
        score += 20
    if "totaln" in compact_cols or "totalngplant" in compact_cols:
        score += 10
    return score


def find_phenotype_file(image_root: str | Path = "image", target: str | None = None) -> Path:
    """Find the most complete phenotype xlsx file."""
    image_root = Path(image_root)
    search_dirs = [Path.cwd(), image_root]
    files: list[Path] = []
    for folder in search_dirs:
        if folder.exists():
            files.extend(path for path in folder.glob("*.xlsx") if not path.name.startswith("~$"))
    candidates = [(path, _score_phenotype_file(path, target)) for path in set(files)]
    if target:
        ranked = sorted(
            candidates,
            key=lambda item: (-item[0].stat().st_mtime, -item[1], str(item[0])),
        )
    else:
        ranked = sorted(candidates, key=lambda item: (-item[1], str(item[0])))
    ranked = [(path, score) for path, score in ranked if score >= 0]
    if not ranked:
        raise FileNotFoundError(
            f"No phenotype .xlsx file with plot_id/rep/nitrogen columns found in {Path.cwd()} or {image_root}"
        )
    return ranked[0][0]


def read_phenotype_table(
    phenotype_file: str | Path | None = None,
    image_root: str | Path = "image",
) -> pd.DataFrame:
    """Read and lightly standardize the phenotype table."""
    path = Path(phenotype_file) if phenotype_file else find_phenotype_file(image_root)
    df = pd.read_excel(path)

    required = {"plot_id", "rep", "nitrogen"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Phenotype table is missing required columns: {sorted(missing)}")

    df = df.copy()
    df["plot_id"] = pd.to_numeric(df["plot_id"], errors="coerce").astype("Int64")
    df["rep"] = pd.to_numeric(df["rep"], errors="coerce").astype("Int64")
    df["nitrogen"] = df["nitrogen"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["plot_id", "rep"])
    df["plot_id"] = df["plot_id"].astype(int)
    df["rep"] = df["rep"].astype(int)
    return df


def parse_image_filename(path: Path) -> dict[str, object] | None:
    """Parse metadata encoded in a sample image filename."""
    match = FILENAME_RE.search(path.stem)
    if not match:
        return None
    info = match.groupdict()
    return {
        "year": int(info["year"]),
        "rep": int(info["rep"]),
        "nitrogen": info["nitrogen"].upper(),
        "plot_id": int(info["plot_id"]),
        "view": info["view"].upper(),
        "plant": int(info["plant"]),
    }


def iter_image_files(image_root: str | Path = "image") -> Iterable[Path]:
    image_root = Path(image_root)
    for path in image_root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def scan_images(image_root: str | Path = "image") -> pd.DataFrame:
    """Scan image files and return parsed image-level metadata."""
    rows: list[dict[str, object]] = []
    skipped = 0
    root = Path(image_root)

    for path in iter_image_files(root):
        parsed = parse_image_filename(path)
        if parsed is None:
            skipped += 1
            continue
        rel_path = path.relative_to(Path.cwd()) if path.is_absolute() else path
        sample_id = (
            f"P{parsed['plot_id']:03d}_R{parsed['rep']}_{parsed['nitrogen']}_"
            f"{parsed['view']}_PL{parsed['plant']}"
        )
        row = {
            "sample_id": sample_id,
            "image_path": _norm_path(rel_path),
            "source_folder": path.parent.name,
            **parsed,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No parsable image files found in {root}")
    df.attrs["skipped_unparsed_images"] = skipped
    return df


def guess_target_column(df: pd.DataFrame, target: str | None = None) -> str:
    """Guess the nitrogen target column when the caller does not specify one."""
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column {target!r} not found. Columns: {list(df.columns)}")
        return target

    lower = {str(col).strip().lower(): col for col in df.columns}
    priority_names = [
        "leaf nitrogen concentration",
        "leaf_nitrogen_concentration",
        "leaf n concentration",
        "leaf_n_concentration",
        "lnc",
        "n_percent",
        "leaf_nitrogen_percent",
        "leaf_n_percent",
        "total_n",
        "totaln",
    ]
    for name in priority_names:
        if name in lower:
            return lower[name]

    for col in df.columns:
        compact = _compact_name(col)
        if compact in {
            "leafnitrogenconcentration",
            "leafnconcentration",
            "leafnitrogenpercent",
            "leafnpercent",
            "lnc",
            "npercent",
        }:
            return col
        if "leaf" in compact and "nitrogen" in compact and "concentration" in compact:
            return col
        if "leaf" in compact and compact.endswith("npercent"):
            return col
        if compact in {"totalngplant", "totalnplant", "totaln"}:
            return col
        if "totaln" in compact:
            return col

    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and col not in {"plot_id", "rep", "year", "plant"}
    ]
    if not numeric_cols:
        raise ValueError("Could not guess target column; please pass --target.")
    return numeric_cols[0]


def build_metadata(
    image_root: str | Path = "image",
    phenotype_file: str | Path | None = None,
    target: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Merge parsed image metadata with plot-level phenotype labels."""
    images = scan_images(image_root)
    if phenotype_file is None and target:
        phenotype_file = find_phenotype_file(image_root, target)
    labels = read_phenotype_table(phenotype_file, image_root)
    target_col = guess_target_column(labels, target)

    key_cols = ["plot_id", "rep", "nitrogen"]
    merged = images.merge(labels, on=key_cols, how="inner", validate="many_to_one")
    merged = merged.dropna(subset=[target_col]).copy()
    merged["target"] = pd.to_numeric(merged[target_col], errors="coerce")
    merged = merged.dropna(subset=["target"]).copy()
    merged["group_plot_rep_n"] = (
        merged["plot_id"].astype(str)
        + "_R"
        + merged["rep"].astype(str)
        + "_"
        + merged["nitrogen"].astype(str)
    )
    if "variety" in merged.columns:
        merged["group_variety"] = merged["variety"].astype(str)
    else:
        merged["group_variety"] = merged["plot_id"].astype(str)

    return merged.reset_index(drop=True), target_col


def save_metadata(
    output_path: str | Path,
    image_root: str | Path = "image",
    phenotype_file: str | Path | None = None,
    target: str | None = None,
) -> tuple[pd.DataFrame, str]:
    metadata, target_col = build_metadata(image_root, phenotype_file, target)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(output_path, index=False, encoding="utf-8-sig")
    return metadata, target_col
