"""Image feature extraction for black-background corn leaf images."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def imread_any(path: str | Path) -> np.ndarray:
    """Read an image from paths that may contain non-ASCII characters."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image: {path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[:, :, 3]
        bgr = image[:, :, :3]
        black = np.zeros_like(bgr)
        image = np.where(alpha[:, :, None] > 0, bgr, black)
    return image


def make_leaf_mask(bgr: np.ndarray, min_value: int = 12) -> np.ndarray:
    """Create a foreground mask for leaves on a black background."""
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


def _safe_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    if values.size == 0:
        return {
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_p10": np.nan,
            f"{prefix}_p25": np.nan,
            f"{prefix}_p50": np.nan,
            f"{prefix}_p75": np.nan,
            f"{prefix}_p90": np.nan,
            f"{prefix}_max": np.nan,
            f"{prefix}_iqr": np.nan,
            f"{prefix}_cv": np.nan,
            f"{prefix}_skew": np.nan,
            f"{prefix}_kurtosis": np.nan,
        }
    values = values.astype(np.float32, copy=False)
    mean = float(np.mean(values))
    std = float(np.std(values))
    p25 = float(np.percentile(values, 25))
    p75 = float(np.percentile(values, 75))
    if std > 1e-8:
        z = (values - mean) / std
        skew = float(np.mean(z**3))
        kurtosis = float(np.mean(z**4) - 3.0)
    else:
        skew = 0.0
        kurtosis = 0.0
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p25": p25,
        f"{prefix}_p50": float(np.percentile(values, 50)),
        f"{prefix}_p75": p75,
        f"{prefix}_p90": float(np.percentile(values, 90)),
        f"{prefix}_max": float(np.max(values)),
        f"{prefix}_iqr": float(p75 - p25),
        f"{prefix}_cv": float(std / (abs(mean) + 1e-6)),
        f"{prefix}_skew": skew,
        f"{prefix}_kurtosis": kurtosis,
    }


def _safe_fraction(mask: np.ndarray) -> float:
    if mask.size == 0:
        return np.nan
    return float(np.mean(mask))


def _histogram_features(
    values: np.ndarray,
    prefix: str,
    bins: int,
    value_range: tuple[float, float],
) -> dict[str, float]:
    if values.size == 0:
        return {f"{prefix}_hist_{idx:02d}": np.nan for idx in range(bins)}
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    denom = max(float(hist.sum()), 1.0)
    return {f"{prefix}_hist_{idx:02d}": float(count / denom) for idx, count in enumerate(hist)}


def _color_features(bgr: np.ndarray, mask_bool: np.ndarray) -> dict[str, float]:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    out: dict[str, float] = {}
    spaces = {
        "rgb": (rgb, ["r", "g", "b"]),
        "hsv": (hsv, ["h", "s", "v"]),
        "lab": (lab, ["l", "a", "b_lab"]),
    }
    for space_name, (arr, names) in spaces.items():
        pixels = arr[mask_bool]
        for idx, channel_name in enumerate(names):
            out.update(_safe_stats(pixels[:, idx].astype(np.float32), f"f_{space_name}_{channel_name}"))

    pixels = rgb[mask_bool].astype(np.float32) / 255.0
    hsv_pixels = hsv[mask_bool].astype(np.float32)
    lab_pixels = lab[mask_bool].astype(np.float32)
    r = pixels[:, 0]
    g = pixels[:, 1]
    b = pixels[:, 2]
    eps = 1e-6
    indices = {
        "exg": 2 * g - r - b,
        "exr": 1.4 * r - g,
        "exgr": (2 * g - r - b) - (1.4 * r - g),
        "cive_like": (2 * g - r - b) - (1.4 * r - g),
        "woebbecke": (g - b) / (r - g + eps),
        "ndi": (g - r) / (g + r + b + eps),
        "veg": g / (r ** 0.667 * b ** 0.333 + eps),
        "chlorophyll_index": (g - r) / (b + eps),
        "red_green_ratio": r / (g + eps),
        "green_red_ratio": g / (r + eps),
        "vari": (g - r) / (g + r - b + eps),
        "gli": (2 * g - r - b) / (2 * g + r + b + eps),
        "ngrdi": (g - r) / (g + r + eps),
        "mgrvi": (g * g - r * r) / (g * g + r * r + eps),
        "rgbvi": (g * g - b * r) / (g * g + b * r + eps),
        "green_minus_red": g - r,
        "green_minus_blue": g - b,
        "red_minus_blue": r - b,
        "g_ratio": g / (r + g + b + eps),
        "r_ratio": r / (r + g + b + eps),
        "b_ratio": b / (r + g + b + eps),
    }
    for name, values in indices.items():
        out.update(_safe_stats(values, f"f_index_{name}"))


    # --- Color diversity / complexity metrics ---
    for ch_idx, ch_name in enumerate(["r", "g", "b"]):
        ch_vals = pixels[:, ch_idx]
        if ch_vals.size > 0:
            hist, _ = np.histogram(ch_vals, bins=32, range=(0, 1))
            hist_p = hist / max(hist.sum(), 1.0)
            ev = -np.sum(hist_p[hist_p > 0] * np.log2(hist_p[hist_p > 0]))
            out["f_color_" + ch_name + "_entropy"] = float(ev)

    # 3D RGB color volume
    if pixels.shape[0] > 10:
        centered = pixels - pixels.mean(axis=0)
        cov_m = np.cov(centered.T)
        eigvals = np.linalg.eigvalsh(cov_m)
        out["f_color_rgb_volume"] = float(np.sqrt(np.max(eigvals)))
        out["f_color_rgb_spread"] = float(np.sqrt(np.sum(eigvals)))
    else:
        out["f_color_rgb_volume"] = np.nan
        out["f_color_rgb_spread"] = np.nan

    # HSV variability
    if hsv_pixels.size > 0:
        for ch_idx, ch_name in enumerate(["h", "s", "v"]):
            ch_vals = hsv_pixels[:, ch_idx]
            mean_cv = float(np.mean(ch_vals))
            std_cv = float(np.std(ch_vals))
            out["f_hsv_" + ch_name + "_cv"] = float(std_cv / (mean_cv + eps))
    if hsv_pixels.size:
        h = hsv_pixels[:, 0]
        s = hsv_pixels[:, 1]
        v = hsv_pixels[:, 2]
        hue_rad = h / 180.0 * 2.0 * math.pi
        sin_mean = float(np.mean(np.sin(hue_rad)))
        cos_mean = float(np.mean(np.cos(hue_rad)))
        hue_concentration = math.sqrt(sin_mean * sin_mean + cos_mean * cos_mean)
        out.update(
            {
                "f_color_green_fraction": _safe_fraction((h >= 35) & (h <= 90) & (s >= 35)),
                "f_color_yellow_fraction": _safe_fraction((h >= 18) & (h < 35) & (s >= 30)),
                "f_color_brown_fraction": _safe_fraction((h < 18) & (s >= 25) & (v < 180)),
                "f_color_pale_fraction": _safe_fraction((s < 55) & (v > 110)),
                "f_color_dark_fraction": _safe_fraction(v < 80),
                "f_color_high_saturation_fraction": _safe_fraction(s > 120),
                "f_hsv_h_sin_mean": sin_mean,
                "f_hsv_h_cos_mean": cos_mean,
                "f_hsv_h_circular_std": float(math.sqrt(max(-2.0 * math.log(max(hue_concentration, 1e-6)), 0.0))),
            }
        )
        out.update(_histogram_features(h, "f_hsv_h", bins=12, value_range=(0.0, 180.0)))
        out.update(_histogram_features(s, "f_hsv_s", bins=8, value_range=(0.0, 256.0)))
        out.update(_histogram_features(v, "f_hsv_v", bins=8, value_range=(0.0, 256.0)))
    else:
        out.update(
            {
                "f_color_green_fraction": np.nan,
                "f_color_yellow_fraction": np.nan,
                "f_color_brown_fraction": np.nan,
                "f_color_pale_fraction": np.nan,
                "f_color_dark_fraction": np.nan,
                "f_color_high_saturation_fraction": np.nan,
                "f_hsv_h_sin_mean": np.nan,
                "f_hsv_h_cos_mean": np.nan,
                "f_hsv_h_circular_std": np.nan,
            }
        )
        out.update(_histogram_features(np.array([]), "f_hsv_h", bins=12, value_range=(0.0, 180.0)))
        out.update(_histogram_features(np.array([]), "f_hsv_s", bins=8, value_range=(0.0, 256.0)))
        out.update(_histogram_features(np.array([]), "f_hsv_v", bins=8, value_range=(0.0, 256.0)))

    if lab_pixels.size:
        out["f_color_lab_green_red_balance"] = float(np.mean(lab_pixels[:, 1] - 128.0))
        out["f_color_lab_blue_yellow_balance"] = float(np.mean(lab_pixels[:, 2] - 128.0))
    else:
        out["f_color_lab_green_red_balance"] = np.nan
        out["f_color_lab_blue_yellow_balance"] = np.nan
    return out


def _shape_features(mask: np.ndarray) -> dict[str, float]:
    mask_bool = mask > 0
    area = int(mask_bool.sum())
    height, width = mask.shape
    out: dict[str, float] = {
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
    contour_count = len(contours)
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    perimeter = float(cv2.arcLength(largest, closed=True))
    contour_area = float(cv2.contourArea(largest))
    hull = cv2.convexHull(largest)
    hull_area = float(cv2.contourArea(hull))
    extent = contour_area / max(w * h, 1)
    circularity = 4 * math.pi * contour_area / max(perimeter * perimeter, 1e-6)
    solidity = contour_area / max(hull_area, 1e-6)
    out.update(
        {
            "f_bbox_width": float(w),
            "f_bbox_height": float(h),
            "f_bbox_aspect": float(w / max(h, 1)),
            "f_extent": float(extent),
            "f_perimeter": float(perimeter),
            "f_circularity": float(circularity),
            "f_solidity": float(solidity),
            "f_contour_count": float(contour_count),
        }
    )
    return out


def _crop_to_mask(gray: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    coords = cv2.findNonZero(mask)
    if coords is None:
        return gray, mask
    x, y, w, h = cv2.boundingRect(coords)
    return gray[y : y + h, x : x + w], mask[y : y + h, x : x + w]


def _glcm_features(gray: np.ndarray, mask: np.ndarray, levels: int = 16) -> dict[str, float]:
    gray_crop, mask_crop = _crop_to_mask(gray, mask)
    max_side = max(gray_crop.shape[:2])
    if max_side > 300:
        scale = 300.0 / max_side
        gray_crop = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_crop = cv2.resize(mask_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    quant = np.clip((gray_crop.astype(np.float32) / 256.0 * levels).astype(np.int32), 0, levels - 1)
    valid = mask_crop > 0
    matrix = np.zeros((levels, levels), dtype=np.float64)

    offsets = [(0, 1), (1, 0)]
    for dy, dx in offsets:
        y0 = slice(0, -dy or None)
        y1 = slice(dy, None)
        x0 = slice(0, -dx or None)
        x1 = slice(dx, None)
        m = valid[y0, x0] & valid[y1, x1]
        if not np.any(m):
            continue
        a = quant[y0, x0][m]
        b = quant[y1, x1][m]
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
    contrast = np.sum((i - j) ** 2 * p)
    homogeneity = np.sum(p / (1.0 + np.abs(i - j)))
    energy = np.sqrt(np.sum(p**2))
    entropy = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    return {
        "f_glcm_contrast": float(contrast),
        "f_glcm_homogeneity": float(homogeneity),
        "f_glcm_energy": float(energy),
        "f_glcm_entropy": float(entropy),
    }


def _texture_features(bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask_bool = mask > 0
    values = gray[mask_bool].astype(np.float32)
    out = _safe_stats(values, "f_gray")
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
    out.update(_glcm_features(gray, mask))
    out.update(_lbp_features(gray, mask))
    out.update(_gabor_features(gray, mask))
    out.update(_edge_density_features(gray, mask))
    return out


def _lbp_features(gray: np.ndarray, mask: np.ndarray, bins: int = 16) -> dict[str, float]:
    gray_crop, mask_crop = _crop_to_mask(gray, mask)
    max_side = max(gray_crop.shape[:2])
    if max_side > 300:
        scale = 300.0 / max_side
        gray_crop = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_crop = cv2.resize(mask_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    if gray_crop.shape[0] < 3 or gray_crop.shape[1] < 3:
        return {f"f_lbp_hist_{idx:02d}": np.nan for idx in range(bins)}

    center = gray_crop[1:-1, 1:-1]
    valid = mask_crop[1:-1, 1:-1] > 0
    if not np.any(valid):
        return {f"f_lbp_hist_{idx:02d}": np.nan for idx in range(bins)}

    lbp = np.zeros(center.shape, dtype=np.uint8)
    neighbors = [
        gray_crop[:-2, :-2],
        gray_crop[:-2, 1:-1],
        gray_crop[:-2, 2:],
        gray_crop[1:-1, 2:],
        gray_crop[2:, 2:],
        gray_crop[2:, 1:-1],
        gray_crop[2:, :-2],
        gray_crop[1:-1, :-2],
    ]
    for bit, neighbor in enumerate(neighbors):
        lbp |= ((neighbor >= center).astype(np.uint8) << bit)

    values = lbp[valid].astype(np.float32)
    out = _histogram_features(values, "f_lbp", bins=bins, value_range=(0.0, 256.0))
    out.update(_safe_stats(values, "f_lbp_code"))
    return out




def _gabor_features(gray, mask):
    """Gabor filter responses at multiple scales and orientations.
    Captures orientation-specific texture (e.g. leaf venation).
    """
    gray_crop, mask_crop = _crop_to_mask(gray, mask)
    max_side = max(gray_crop.shape[:2])
    if max_side > 400:
        scale = 400.0 / max_side
        gray_crop = cv2.resize(gray_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask_crop = cv2.resize(mask_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    mask_bool = mask_crop > 0
    if not np.any(mask_bool):
        return {}
    out = {}
    thetas = [0, math.pi / 4, math.pi / 2, 3 * math.pi / 4]
    lambdas = [6.0, 12.0, 24.0]
    for li, lam in enumerate(lambdas):
        for ti, theta in enumerate(thetas):
            sigma = lam * 0.56
            ksize = int(3 * sigma * 2 + 1) | 1
            ksize = max(ksize, 3)
            ksize = min(ksize, 63)
            kernel = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, gamma=0.5, psi=0, ktype=cv2.CV_64F)
            filtered = cv2.filter2D(gray_crop, cv2.CV_64F, kernel)
            response = filtered[mask_bool]
            prefix = "f_gabor_s" + str(li) + "_o" + str(ti)
            if response.size > 0:
                out.update(_safe_stats(response, prefix))
                out[prefix + "_energy"] = float(np.mean(response ** 2))
            else:
                for stat in ["mean", "std"]:
                    out[prefix + "_" + stat] = np.nan
                out[prefix + "_energy"] = np.nan
    # Cross-orientation anisotropy
    for li in range(len(lambdas)):
        energies = []
        for ti in range(len(thetas)):
            key = "f_gabor_s" + str(li) + "_o" + str(ti) + "_energy"
            val = out.get(key)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                energies.append(float(val))
        if len(energies) >= 2:
            out["f_gabor_s" + str(li) + "_anisotropy"] = float(np.std(energies) / (np.mean(energies) + 1e-6))
    return out


def _edge_density_features(gray, mask):
    """Edge/vein density as proxy for leaf structure changes."""
    mask_bool = mask > 0
    masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
    total_leaf_px = max(int(mask_bool.sum()), 1)
    edges = cv2.Canny(masked_gray, 30, 100)
    edge_density = float(edges[mask_bool].astype(np.float32).sum() / total_leaf_px)
    sobel_x = cv2.Sobel(masked_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(masked_gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    strong_edge_frac = float(np.mean((sobel_mag[mask_bool] > 50).astype(np.float32)))
    return {"f_edge_density_canny": edge_density, "f_edge_density_strong_sobel": strong_edge_frac}


def _spatial_segment_features(bgr, mask, n_segments=3):
    """Divide leaf into vertical segments (tip-to-base gradient)."""
    mask_bool = mask > 0
    if not np.any(mask_bool):
        return {}
    rows = np.any(mask_bool, axis=1)
    row_indices = np.where(rows)[0]
    top, bottom = int(row_indices[0]), int(row_indices[-1])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    segment_height = max(1, (bottom - top + 1) // n_segments)
    out = {}
    eps_local = 1e-6
    for seg_idx in range(n_segments):
        seg_top = top + seg_idx * segment_height
        seg_bot = seg_top + segment_height if seg_idx < n_segments - 1 else bottom + 1
        seg_mask = mask_bool[seg_top:seg_bot, :]
        if seg_mask.sum() < 10:
            continue
        prefix = "f_seg" + str(seg_idx)
        seg_pixels = rgb[seg_top:seg_bot, :, :][seg_mask]
        r_ch, g_ch, b_ch = seg_pixels[:, 0], seg_pixels[:, 1], seg_pixels[:, 2]
        out[prefix + "_mean_r"] = float(np.mean(r_ch))
        out[prefix + "_mean_g"] = float(np.mean(g_ch))
        out[prefix + "_mean_b"] = float(np.mean(b_ch))
        out[prefix + "_exg"] = float(np.mean(2 * g_ch - r_ch - b_ch))
        out[prefix + "_vari"] = float(np.mean((g_ch - r_ch) / (g_ch + r_ch - b_ch + eps_local)))
        out[prefix + "_ngrdi"] = float(np.mean((g_ch - r_ch) / (g_ch + r_ch + eps_local)))
    seg_pairs = [("f_seg0", "f_seg2"), ("f_seg0", "f_seg1"), ("f_seg1", "f_seg2")]
    for prefix_a, prefix_b in seg_pairs:
        for var_name in ["mean_r", "mean_g", "mean_b", "exg", "vari", "ngrdi"]:
            key_a = prefix_a + "_" + var_name
            key_b = prefix_b + "_" + var_name
            if key_a in out and key_b in out:
                grad_key = "f_grad_" + prefix_a[5:] + "_" + prefix_b[5:] + "_" + var_name
                out[grad_key] = float(out[key_b] - out[key_a])
    return out
def extract_image_features(image_path: str | Path) -> dict[str, float | str]:
    """Extract color, shape, and texture features for one image."""
    bgr = imread_any(image_path)
    mask = make_leaf_mask(bgr)
    mask_bool = mask > 0
    features: dict[str, float | str] = {"image_path": str(image_path).replace("\\", "/")}
    features.update(_shape_features(mask))
    features.update(_color_features(bgr, mask_bool))
    features.update(_texture_features(bgr, mask))
    features.update(_spatial_segment_features(bgr, mask))
    return features


def extract_features_for_metadata(
    metadata: pd.DataFrame,
    output_csv: str | Path,
    limit: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Extract image features for a metadata dataframe and cache them as CSV."""
    output_csv = Path(output_csv)
    if output_csv.exists() and not force:
        return pd.read_csv(output_csv)

    df = metadata.copy()
    if limit and limit > 0:
        df = df.head(limit)

    rows: list[dict[str, float | str]] = []
    total = len(df)
    for idx, path in enumerate(df["image_path"], start=1):
        try:
            rows.append(extract_image_features(path))
        except Exception as exc:
            rows.append({"image_path": path, "feature_error": str(exc)})
        if idx == 1 or idx % 100 == 0 or idx == total:
            print(f"Extracted features: {idx}/{total}")

    features = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_csv, index=False, encoding="utf-8-sig")
    return features
