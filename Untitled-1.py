"""
Corn leaf image nitrogen prediction baseline.

This is a legacy complete single-file version kept for reference. The current
recommended project entry points are the top-level scripts plus the
corn_nitrogen_ai/ package. For the latest model and demo, use:

    python -B demo_app.py --host 127.0.0.1 --port 8765 --open-browser

Current demo model:

    outputs/final_models/leaf_nitrogen_r3_pl1_hybrid_vote/model_bundle.joblib

You can still run this single-file version directly:

    python Untitled-1.py --limit 300 --fast --force-features

Clearer project entry points were also added:

    python check_dataset.py
    python run_baseline.py --view R3 --plant 1 --feature-set color_texture --fast
    python run_experiments.py --views R1 R3 V5 V10 --plants 1 2 --fast
    python predict_image.py --model-bundle outputs/baseline/model_bundle.joblib <image_path>

Run a stronger single-view baseline:

    python Untitled-1.py --view R3 --plant 1 --feature-set color_texture --fast --output-dir outputs/r3_pl1_leaf_n_baseline

Predict one image after training:

    python Untitled-1.py --predict image/R1/repeat1/example.png --model-bundle outputs/r1_pl1_baseline/model_bundle.joblib

Notes:
- The script auto-detects the most complete phenotype workbook.
- The current default target is Leaf nitrogen concentration.
- You can pass another target, such as --target "TotalN".
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from sklearn.metrics import root_mean_squared_error
except ImportError:
    from sklearn.metrics import mean_squared_error

    def root_mean_squared_error(y_true, y_pred):
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

FILENAME_RE = re.compile(
    r"(?P<year>\d{4})_XY_R(?P<rep>\d+)_(?P<nitrogen>HN|LN|0N)_"
    r"P(?P<plot_id>\d+)_(?P<view>[A-Za-z0-9]+)_PL(?P<plant>\d+)",
    re.IGNORECASE,
)

FEATURE_GROUPS = {
    "color": ("f_rgb_", "f_hsv_", "f_lab_"),
    "vegetation": ("f_index_",),
    "shape": (
        "f_area_",
        "f_bbox_",
        "f_extent",
        "f_perimeter",
        "f_circularity",
        "f_solidity",
        "f_contour_count",
    ),
    "texture": ("f_gray_", "f_laplacian_", "f_sobel_", "f_glcm_"),
}

FEATURE_SETS = {
    "all": ("color", "vegetation", "shape", "texture"),
    "color": ("color",),
    "vegetation": ("vegetation",),
    "shape": ("shape",),
    "texture": ("texture",),
    "color_vegetation": ("color", "vegetation"),
    "color_shape": ("color", "shape"),
    "color_texture": ("color", "texture"),
    "color_vegetation_shape": ("color", "vegetation", "shape"),
    "color_vegetation_texture": ("color", "vegetation", "texture"),
}


def norm_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def compact_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def score_phenotype_file(path: Path) -> int:
    try:
        columns = pd.read_excel(path, nrows=0).columns
    except Exception:
        return -1
    compact_cols = {compact_name(col) for col in columns}
    if not {"plotid", "rep", "nitrogen"}.issubset(compact_cols):
        return -1
    score = 10 + len(columns)
    if "leafnitrogenconcentration" in compact_cols:
        score += 100
    if "stemnitrogenconcentration" in compact_cols:
        score += 20
    if "grainnitrogenconcentration" in compact_cols:
        score += 20
    if "totaln" in compact_cols or "totalngplant" in compact_cols:
        score += 10
    return score


def find_phenotype_file(image_root: str | Path = "image") -> Path:
    image_root = Path(image_root)
    files: list[Path] = []
    for folder in [Path.cwd(), image_root]:
        if folder.exists():
            files.extend(path for path in folder.glob("*.xlsx") if not path.name.startswith("~$"))
    ranked = sorted(
        ((path, score_phenotype_file(path)) for path in set(files)),
        key=lambda item: (-item[1], str(item[0])),
    )
    ranked = [(path, score) for path, score in ranked if score >= 0]
    if not ranked:
        raise FileNotFoundError("No phenotype xlsx file found.")
    return ranked[0][0]


def read_phenotype_table(
    phenotype_file: str | Path | None = None,
    image_root: str | Path = "image",
) -> pd.DataFrame:
    path = Path(phenotype_file) if phenotype_file else find_phenotype_file(image_root)
    df = pd.read_excel(path)

    required = {"plot_id", "rep", "nitrogen"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Phenotype table is missing columns: {sorted(missing)}")

    df = df.copy()
    df["plot_id"] = pd.to_numeric(df["plot_id"], errors="coerce").astype("Int64")
    df["rep"] = pd.to_numeric(df["rep"], errors="coerce").astype("Int64")
    df["nitrogen"] = df["nitrogen"].astype(str).str.upper().str.strip()
    df = df.dropna(subset=["plot_id", "rep"])
    df["plot_id"] = df["plot_id"].astype(int)
    df["rep"] = df["rep"].astype(int)
    return df


def parse_image_filename(path: Path) -> dict[str, object] | None:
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


def iter_image_files(image_root: str | Path = "image"):
    for path in Path(image_root).rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            yield path


def scan_images(image_root: str | Path = "image") -> pd.DataFrame:
    rows = []
    skipped = 0
    for path in iter_image_files(image_root):
        parsed = parse_image_filename(path)
        if parsed is None:
            skipped += 1
            continue

        sample_id = (
            f"P{parsed['plot_id']:03d}_R{parsed['rep']}_{parsed['nitrogen']}_"
            f"{parsed['view']}_PL{parsed['plant']}"
        )
        rows.append(
            {
                "sample_id": sample_id,
                "image_path": norm_path(path),
                "source_folder": path.parent.name,
                **parsed,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No parsable image files found in {image_root}")
    if skipped:
        print(f"Skipped unparsed image files: {skipped}")
    return df


def guess_target_column(df: pd.DataFrame, target: str | None = None) -> str:
    if target:
        if target not in df.columns:
            raise ValueError(f"Target column not found: {target}. Columns: {list(df.columns)}")
        return target

    lower = {str(col).strip().lower(): col for col in df.columns}
    for name in [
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
    ]:
        if name in lower:
            return lower[name]

    for col in df.columns:
        compact = compact_name(col)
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
        if "totaln" in compact:
            return col

    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and col not in {"plot_id", "rep", "year", "plant"}
    ]
    if not numeric_cols:
        raise ValueError("Could not guess target column. Please pass --target.")
    return numeric_cols[0]


def build_metadata(args: argparse.Namespace) -> tuple[pd.DataFrame, str]:
    images = scan_images(args.image_root)
    labels = read_phenotype_table(args.phenotype_file, args.image_root)
    target_col = guess_target_column(labels, args.target)

    merged = images.merge(
        labels,
        on=["plot_id", "rep", "nitrogen"],
        how="inner",
        validate="many_to_one",
    )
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


def imread_any(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        bgr = image[:, :, :3]
        image = np.where(alpha[:, :, None] > 0, bgr, np.zeros_like(bgr))
    return image


def make_leaf_mask(bgr: np.ndarray, min_value: int = 12) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    max_channel = bgr.max(axis=2)
    mask = ((gray > min_value) | (max_channel > min_value * 2)).astype(np.uint8) * 255
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros(mask.shape, dtype=np.uint8)
    min_area = max(50, int(0.0005 * mask.shape[0] * mask.shape[1]))
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            cv2.drawContours(cleaned, [contour], -1, 255, thickness=cv2.FILLED)
    return cleaned


def safe_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p50": np.nan,
            f"{prefix}_p90": np.nan,
        }
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p50": float(np.percentile(values, 50)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
    }


def color_features(bgr: np.ndarray, mask_bool: np.ndarray) -> dict[str, float]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    out = {}

    for space_name, arr, names in [
        ("rgb", rgb, ["r", "g", "b"]),
        ("hsv", hsv, ["h", "s", "v"]),
        ("lab", lab, ["l", "a", "b_lab"]),
    ]:
        pixels = arr[mask_bool]
        for idx, channel_name in enumerate(names):
            out.update(safe_stats(pixels[:, idx].astype(np.float32), f"f_{space_name}_{channel_name}"))

    pixels = rgb[mask_bool].astype(np.float32) / 255.0
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]
    eps = 1e-6
    indices = {
        "exg": 2 * g - r - b,
        "exr": 1.4 * r - g,
        "vari": (g - r) / (g + r - b + eps),
        "gli": (2 * g - r - b) / (2 * g + r + b + eps),
        "ngrdi": (g - r) / (g + r + eps),
        "g_ratio": g / (r + g + b + eps),
        "r_ratio": r / (r + g + b + eps),
        "b_ratio": b / (r + g + b + eps),
    }
    for name, values in indices.items():
        out.update(safe_stats(values, f"f_index_{name}"))
    return out


def shape_features(mask: np.ndarray) -> dict[str, float]:
    mask_bool = mask > 0
    area = int(mask_bool.sum())
    height, width = mask.shape
    out = {
        "f_area_px": float(area),
        "f_area_ratio": float(area / max(height * width, 1)),
    }
    if area == 0:
        out.update(
            {
                "f_bbox_width": np.nan,
                "f_bbox_height": np.nan,
                "f_bbox_aspect": np.nan,
                "f_extent": np.nan,
                "f_perimeter": np.nan,
                "f_circularity": np.nan,
                "f_solidity": np.nan,
                "f_contour_count": 0.0,
            }
        )
        return out

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    perimeter = float(cv2.arcLength(largest, closed=True))
    contour_area = float(cv2.contourArea(largest))
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    out.update(
        {
            "f_bbox_width": float(w),
            "f_bbox_height": float(h),
            "f_bbox_aspect": float(w / max(h, 1)),
            "f_extent": float(contour_area / max(w * h, 1)),
            "f_perimeter": float(perimeter),
            "f_circularity": float(4 * math.pi * contour_area / max(perimeter * perimeter, 1e-6)),
            "f_solidity": float(contour_area / max(hull_area, 1e-6)),
            "f_contour_count": float(len(contours)),
        }
    )
    return out


def crop_to_mask(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = cv2.findNonZero(mask)
    if coords is None:
        return gray, mask
    x, y, w, h = cv2.boundingRect(coords)
    return gray[y : y + h, x : x + w], mask[y : y + h, x : x + w]


def glcm_features(gray: np.ndarray, mask: np.ndarray, levels: int = 16) -> dict[str, float]:
    gray_crop, mask_crop = crop_to_mask(gray, mask)
    max_side = max(gray_crop.shape[:2])
    if max_side > 300:
        scale = 300.0 / max_side
        gray_crop = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_crop = cv2.resize(mask_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    quant = np.clip((gray_crop.astype(np.float32) / 256.0 * levels).astype(np.int32), 0, levels - 1)
    valid = mask_crop > 0
    matrix = np.zeros((levels, levels), dtype=np.float64)

    for dy, dx in [(0, 1), (1, 0)]:
        y0 = slice(0, -dy or None)
        y1 = slice(dy, None)
        x0 = slice(0, -dx or None)
        x1 = slice(dx, None)
        good = valid[y0, x0] & valid[y1, x1]
        if not np.any(good):
            continue
        a = quant[y0, x0][good]
        b = quant[y1, x1][good]
        np.add.at(matrix, (a, b), 1)
        np.add.at(matrix, (b, a), 1)

    total = matrix.sum()
    if total <= 0:
        return {
            "f_glcm_contrast": np.nan,
            "f_glcm_homogeneity": np.nan,
            "f_glcm_energy": np.nan,
            "f_glcm_entropy": np.nan,
        }

    p = matrix / total
    i, j = np.indices(p.shape)
    return {
        "f_glcm_contrast": float(np.sum((i - j) ** 2 * p)),
        "f_glcm_homogeneity": float(np.sum(p / (1.0 + np.abs(i - j)))),
        "f_glcm_energy": float(np.sqrt(np.sum(p**2))),
        "f_glcm_entropy": float(-np.sum(p[p > 0] * np.log2(p[p > 0]))),
    }


def texture_features(bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask_bool = mask > 0
    values = gray[mask_bool].astype(np.float32)
    out = safe_stats(values, "f_gray")
    if values.size == 0:
        out.update(
            {
                "f_laplacian_var": np.nan,
                "f_sobel_mean": np.nan,
                "f_glcm_contrast": np.nan,
                "f_glcm_homogeneity": np.nan,
                "f_glcm_energy": np.nan,
                "f_glcm_entropy": np.nan,
            }
        )
        return out

    masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
    lap = cv2.Laplacian(masked_gray, cv2.CV_64F)
    sobel_x = cv2.Sobel(masked_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(masked_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    out.update(
        {
            "f_laplacian_var": float(np.var(lap[mask_bool])),
            "f_sobel_mean": float(np.mean(sobel_mag[mask_bool])),
        }
    )
    out.update(glcm_features(gray, mask))
    return out


def extract_image_features(image_path: str | Path) -> dict[str, float | str]:
    bgr = imread_any(image_path)
    mask = make_leaf_mask(bgr)
    mask_bool = mask > 0
    features = {"image_path": str(image_path).replace("\\", "/")}
    features.update(shape_features(mask))
    features.update(color_features(bgr, mask_bool))
    features.update(texture_features(bgr, mask))
    return features


def extract_features_for_metadata(
    metadata: pd.DataFrame,
    output_csv: Path,
    force: bool,
) -> pd.DataFrame:
    if output_csv.exists() and not force:
        return pd.read_csv(output_csv)

    rows = []
    total = len(metadata)
    for idx, image_path in enumerate(metadata["image_path"], start=1):
        try:
            rows.append(extract_image_features(image_path))
        except Exception as exc:
            rows.append({"image_path": image_path, "feature_error": str(exc)})
        if idx == 1 or idx % 100 == 0 or idx == total:
            print(f"Extracted features: {idx}/{total}")

    features = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return features


def select_feature_columns(feature_cols: list[str], feature_set: str) -> list[str]:
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set={feature_set!r}. Choose from {sorted(FEATURE_SETS)}")
    prefixes = tuple(prefix for group in FEATURE_SETS[feature_set] for prefix in FEATURE_GROUPS[group])
    selected = [col for col in feature_cols if col.startswith(prefixes)]
    if not selected:
        raise ValueError(f"No feature columns selected for feature_set={feature_set!r}")
    return selected


def filter_metadata(metadata: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    df = metadata.copy()
    if args.view.lower() != "all":
        df = df[df["view"].astype(str).str.upper() == args.view.upper()]
    if args.plant.lower() != "all":
        df = df[df["plant"].astype(str) == str(args.plant)]
    if args.limit and args.limit > 0:
        df = df.sample(n=min(args.limit, len(df)), random_state=args.seed)
    return df.reset_index(drop=True)


def make_split(df: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(df))
    if args.split == "random":
        stratify = df["nitrogen"] if "nitrogen" in df.columns else None
        train_idx, test_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=stratify,
        )
        return np.array(train_idx), np.array(test_idx)

    if args.group_col not in df.columns:
        raise ValueError(f"Group column not found: {args.group_col}")
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(df, groups=df[args.group_col]))
    return train_idx, test_idx


def make_models(seed: int, fast: bool) -> dict[str, object]:
    tree_count = 120 if fast else 300
    models = {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=tree_count,
            random_state=seed,
            n_jobs=-1,
            max_features="sqrt",
            min_samples_leaf=2,
        ),
    }
    if not fast:
        models["svr_rbf"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", SVR(C=10.0, epsilon=0.05, gamma="scale")),
            ]
        )
    return models


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_predictions(predictions: pd.DataFrame, output_path: Path, title: str) -> None:
    plt.figure(figsize=(6, 6))
    y_true = predictions["y_true"].to_numpy()
    y_pred = predictions["y_pred"].to_numpy()
    plt.scatter(y_true, y_pred, s=18, alpha=0.7)
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("Measured target")
    plt.ylabel("Predicted target")
    plt.title(title)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_feature_importance(model: object, feature_cols: list[str], output_path: Path) -> None:
    base_model = model
    if isinstance(model, Pipeline):
        base_model = model.named_steps.get("model", model)
    if not hasattr(base_model, "feature_importances_"):
        return
    importance = pd.DataFrame(
        {"feature": feature_cols, "importance": getattr(base_model, "feature_importances_")}
    ).sort_values("importance", ascending=False)
    importance.to_csv(output_path, index=False, encoding="utf-8-sig")


def check_data(args: argparse.Namespace) -> None:
    metadata, target_col = build_metadata(args)
    print(f"target_column: {target_col}")
    print(f"matched_rows: {len(metadata)}")
    print(f"groups_plot_rep_n: {metadata['group_plot_rep_n'].nunique()}")
    if "variety" in metadata.columns:
        print(f"varieties: {metadata['variety'].nunique()}")
    for col in ["nitrogen", "view", "rep", "plant"]:
        print(f"\n{col}:")
        print(metadata[col].value_counts().sort_index().to_string())


def train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Step 1: Build metadata")
    print("=" * 70)
    metadata, target_col = build_metadata(args)
    metadata = filter_metadata(metadata, args)
    if metadata.empty:
        raise ValueError("No samples remain after filtering.")
    metadata.to_csv(output_dir / "metadata.csv", index=False, encoding="utf-8-sig")

    print(f"Target column: {target_col}")
    print(f"Rows after filtering: {len(metadata)}")
    print(metadata["nitrogen"].value_counts().sort_index().to_string())

    print("=" * 70)
    print("Step 2: Extract image features")
    print("=" * 70)
    features = extract_features_for_metadata(
        metadata=metadata,
        output_csv=output_dir / "features.csv",
        force=args.force_features,
    )

    df = metadata.merge(features, on="image_path", how="inner")
    df = df.dropna(subset=["target"]).reset_index(drop=True)
    all_feature_cols = [col for col in df.columns if col.startswith("f_")]
    feature_cols = select_feature_columns(all_feature_cols, args.feature_set)
    if len(df) < 10:
        raise ValueError(f"Too few rows for training: {len(df)}")
    if not feature_cols:
        raise ValueError("No feature columns were extracted.")

    X = df[feature_cols]
    y = df["target"].astype(float).to_numpy()
    train_idx, test_idx = make_split(df, args)

    print("=" * 70)
    print("Step 3: Train regression baselines")
    print("=" * 70)
    models = make_models(args.seed, args.fast)
    metrics_rows = []
    predictions_by_model = {}
    best_name = None
    best_rmse = float("inf")
    best_model = None

    base_cols = ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant"]
    if "variety" in df.columns:
        base_cols.append("variety")

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X.iloc[train_idx], y[train_idx])
        pred_train = model.predict(X.iloc[train_idx])
        pred_test = model.predict(X.iloc[test_idx])
        train_metrics = evaluate(y[train_idx], pred_train)
        test_metrics = evaluate(y[test_idx], pred_test)
        metrics_rows.append({"model": name, "split": "train", **train_metrics})
        metrics_rows.append({"model": name, "split": "test", **test_metrics})

        pred_df = df.iloc[test_idx][base_cols].copy()
        pred_df["model"] = name
        pred_df["y_true"] = y[test_idx]
        pred_df["y_pred"] = pred_test
        pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
        predictions_by_model[name] = pred_df

        if test_metrics["rmse"] < best_rmse:
            best_name = name
            best_rmse = test_metrics["rmse"]
            best_model = model

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    all_predictions = pd.concat(predictions_by_model.values(), ignore_index=True)
    all_predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")

    if best_model is None or best_name is None:
        raise RuntimeError("No model was trained.")

    joblib.dump(best_model, output_dir / "best_model.joblib")
    joblib.dump(
        {
            "model": best_model,
            "feature_cols": feature_cols,
            "target_column": str(target_col),
            "best_model": best_name,
            "feature_set": args.feature_set,
        },
        output_dir / "model_bundle.joblib",
    )
    plot_predictions(
        predictions_by_model[best_name],
        output_dir / "pred_vs_true.png",
        f"Best model: {best_name}",
    )
    save_feature_importance(best_model, feature_cols, output_dir / "feature_importance.csv")

    summary = {
        "target_column": str(target_col),
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "all_features": int(len(all_feature_cols)),
        "feature_set": args.feature_set,
        "split": args.split,
        "group_col": args.group_col if args.split == "group" else None,
        "best_model": best_name,
        "best_test_rmse": float(best_rmse),
        "metrics_csv": str(output_dir / "metrics.csv"),
        "predictions_csv": str(output_dir / "predictions.csv"),
    }
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nTest metrics:")
    print(metrics[metrics["split"] == "test"].sort_values("rmse").to_string(index=False))


def predict(args: argparse.Namespace) -> None:
    bundle_path = Path(args.model_bundle)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")
    bundle = joblib.load(bundle_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    target_column = bundle.get("target_column", "target")

    rows = []
    for image_path in args.predict:
        features = extract_image_features(image_path)
        X = pd.DataFrame([features])
        for col in feature_cols:
            if col not in X.columns:
                X[col] = pd.NA
        pred = float(model.predict(X[feature_cols])[0])
        rows.append(
            {
                "image_path": image_path,
                "predicted_target": pred,
                "target_column": target_column,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Corn leaf nitrogen prediction baseline.")
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", default="outputs/baseline")
    parser.add_argument("--view", default="all", help="all, R1, R3, V5, or V10")
    parser.add_argument("--plant", default="all", help="all, 1, or 2")
    parser.add_argument("--limit", type=int, default=0, help="Randomly use first N-like sample count.")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--feature-set", choices=sorted(FEATURE_SETS), default="all")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="group_plot_rep_n")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Skip slower SVR and use fewer trees.")
    parser.add_argument("--check-data", action="store_true", help="Only print data matching report.")
    parser.add_argument("--predict", nargs="+", help="Predict image path(s) using a saved model bundle.")
    parser.add_argument("--model-bundle", default="outputs/baseline/model_bundle.joblib")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.predict:
        predict(args)
    elif args.check_data:
        check_data(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
