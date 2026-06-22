"""Build lightweight U-Net probability-map features.

The classmate U-Net feature cache currently stores handcrafted features from a
hard binary U-Net mask. This script adds complementary statistics from the raw
probability map, then optionally merges them back into an existing feature CSV.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from corn_nitrogen_ai.features import imread_any, make_leaf_mask


CLASSMATE_DIR = Path("classmate") / "课程新模型" / "课程新模型"
if str(CLASSMATE_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(CLASSMATE_DIR.resolve()))

from modules.unet import UNet  # noqa: E402


DEFAULT_BASE_FEATURES = "outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features.csv"
DEFAULT_WEIGHTS = "outputs/classmate_unet_weights_continued_lr3e4_e8/best_unet.pt"
DEFAULT_PROB_FEATURES = "outputs/unet_feature_cache/unet_probability_continued_t052_s256_features.csv"
DEFAULT_COMBINED_FEATURES = (
    "outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features_plus_prob.csv"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-features", default=DEFAULT_BASE_FEATURES)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--prob-output", default=DEFAULT_PROB_FEATURES)
    parser.add_argument("--combined-output", default=DEFAULT_COMBINED_FEATURES)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    return parser


def safe_values(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.asarray([0.0], dtype=np.float32)
    return values


def summarize_values(prefix: str, values: np.ndarray) -> dict[str, float]:
    values = safe_values(values)
    percentiles = np.percentile(values, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    out = {
        f"{prefix}_mean": float(values.mean()),
        f"{prefix}_std": float(values.std()),
        f"{prefix}_min": float(values.min()),
        f"{prefix}_max": float(values.max()),
    }
    for pct, value in zip([1, 5, 10, 25, 50, 75, 90, 95, 99], percentiles):
        out[f"{prefix}_p{pct:02d}"] = float(value)
    return out


def ratio(mask: np.ndarray) -> float:
    return float(np.mean(mask.astype(np.float32))) if mask.size else 0.0


def iou_and_dice(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    denom = float(a.sum() + b.sum())
    iou = inter / union if union > 0 else 0.0
    dice = 2.0 * inter / denom if denom > 0 else 0.0
    return iou, dice


def weighted_color_features(bgr: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    weights = np.asarray(weights, dtype=np.float32)
    total = float(weights.sum())
    if total <= 1e-8:
        return {
            "f_unet_prob_weighted_r_mean": 0.0,
            "f_unet_prob_weighted_g_mean": 0.0,
            "f_unet_prob_weighted_b_mean": 0.0,
            "f_unet_prob_weighted_exg": 0.0,
            "f_unet_prob_weighted_ngrdi": 0.0,
        }
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    r_mean = float((r * weights).sum() / total)
    g_mean = float((g * weights).sum() / total)
    b_mean = float((b * weights).sum() / total)
    exg = float(2.0 * g_mean - r_mean - b_mean)
    ngrdi = float((g_mean - r_mean) / (g_mean + r_mean + 1e-6))
    return {
        "f_unet_prob_weighted_r_mean": r_mean,
        "f_unet_prob_weighted_g_mean": g_mean,
        "f_unet_prob_weighted_b_mean": b_mean,
        "f_unet_prob_weighted_exg": exg,
        "f_unet_prob_weighted_ngrdi": ngrdi,
    }


def probability_features_for_image(bgr: np.ndarray, prob_small: np.ndarray) -> dict[str, float]:
    height, width = bgr.shape[:2]
    prob = cv2.resize(prob_small.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    prob = np.clip(prob, 0.0, 1.0)
    threshold_mask = make_leaf_mask(bgr) > 0

    out: dict[str, float] = {}
    out.update(summarize_values("f_unet_prob", prob))
    out.update(summarize_values("f_unet_prob_leaf", prob[threshold_mask]))
    out.update(summarize_values("f_unet_prob_bg", prob[~threshold_mask]))
    out["f_unet_prob_leaf_bg_mean_gap"] = out["f_unet_prob_leaf_mean"] - out["f_unet_prob_bg_mean"]

    entropy = -(prob * np.log2(prob + 1e-6) + (1.0 - prob) * np.log2(1.0 - prob + 1e-6))
    out["f_unet_prob_entropy_mean"] = float(entropy.mean())
    out["f_unet_prob_entropy_p90"] = float(np.percentile(entropy, 90))
    out["f_unet_prob_uncertain_40_60"] = ratio((prob >= 0.40) & (prob <= 0.60))
    out["f_unet_prob_uncertain_45_55"] = ratio((prob >= 0.45) & (prob <= 0.55))
    out["f_unet_prob_confident_low_high"] = ratio((prob <= 0.10) | (prob >= 0.90))

    sobel_x = cv2.Sobel(prob, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(prob, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(sobel_x, sobel_y)
    out.update(summarize_values("f_unet_prob_grad", grad))

    threshold_area_ratios: list[float] = []
    for threshold in [0.30, 0.40, 0.45, 0.50, 0.52, 0.55, 0.60, 0.70]:
        pred_mask = prob >= threshold
        label = str(threshold).replace(".", "p")
        area_ratio = ratio(pred_mask)
        threshold_area_ratios.append(area_ratio)
        out[f"f_unet_prob_area_t{label}"] = area_ratio
        iou, dice = iou_and_dice(pred_mask, threshold_mask)
        out[f"f_unet_prob_iou_thresholdmask_t{label}"] = iou
        out[f"f_unet_prob_dice_thresholdmask_t{label}"] = dice
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_mask.astype(np.uint8), 8)
        component_areas = stats[1:, cv2.CC_STAT_AREA] if num_labels > 1 else np.asarray([], dtype=np.int32)
        out[f"f_unet_prob_components_t{label}"] = float(len(component_areas))
        out[f"f_unet_prob_largest_component_frac_t{label}"] = (
            float(component_areas.max() / max(pred_mask.sum(), 1)) if component_areas.size else 0.0
        )
    out["f_unet_prob_area_range_30_70"] = float(max(threshold_area_ratios) - min(threshold_area_ratios))

    for seg_idx, (start, end) in enumerate([(0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.0)]):
        top = int(round(height * start))
        bottom = max(top + 1, int(round(height * end)))
        seg_prob = prob[top:bottom, :]
        seg_leaf = threshold_mask[top:bottom, :]
        out[f"f_unet_prob_seg{seg_idx}_mean"] = float(seg_prob.mean())
        out[f"f_unet_prob_seg{seg_idx}_leaf_mean"] = float(safe_values(seg_prob[seg_leaf]).mean())
        out[f"f_unet_prob_seg{seg_idx}_area_t0p52"] = ratio(seg_prob >= 0.52)
    out["f_unet_prob_grad_0_2_mean"] = out["f_unet_prob_seg0_mean"] - out["f_unet_prob_seg2_mean"]
    out["f_unet_prob_leaf_grad_0_2_mean"] = (
        out["f_unet_prob_seg0_leaf_mean"] - out["f_unet_prob_seg2_leaf_mean"]
    )

    out.update(weighted_color_features(bgr, prob))
    return out


def load_model(weights: str | Path, device: torch.device) -> UNet:
    model = UNet(in_channels=3, out_channels=1, depth=3, base_filters=32).to(device)
    state_dict = torch.load(weights, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run(args: argparse.Namespace) -> None:
    base_path = Path(args.base_features)
    prob_output = Path(args.prob_output)
    combined_output = Path(args.combined_output)
    prob_output.parent.mkdir(parents=True, exist_ok=True)
    combined_output.parent.mkdir(parents=True, exist_ok=True)

    base = pd.read_csv(base_path)
    if "image_path" not in base.columns:
        raise ValueError(f"{base_path} must include image_path.")
    image_paths = base["image_path"].dropna().drop_duplicates().tolist()
    if args.limit is not None:
        image_paths = image_paths[: int(args.limit)]

    device = torch.device(args.device)
    model = load_model(args.weights, device)
    rows: list[dict[str, float | str]] = []

    for start in range(0, len(image_paths), int(args.batch_size)):
        batch_paths = image_paths[start : start + int(args.batch_size)]
        bgr_images = [imread_any(path) for path in batch_paths]
        tensors = []
        for bgr in bgr_images:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (int(args.input_size), int(args.input_size)))
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            tensors.append(tensor)
        batch = torch.stack(tensors, dim=0).to(device)
        with torch.no_grad():
            probs = model(batch).detach().cpu().numpy()[:, 0, :, :]
        for image_path, bgr, prob_small in zip(batch_paths, bgr_images, probs):
            row = probability_features_for_image(bgr, prob_small)
            row["image_path"] = str(image_path).replace("\\", "/")
            rows.append(row)
        print(f"Processed {min(start + len(batch_paths), len(image_paths))}/{len(image_paths)} images", flush=True)

    prob_df = pd.DataFrame(rows)
    prob_df.to_csv(prob_output, index=False, encoding="utf-8-sig")
    if args.limit is None:
        combined = base.merge(prob_df, on="image_path", how="left")
        combined.to_csv(combined_output, index=False, encoding="utf-8-sig")
        print(f"Wrote probability features: {prob_output}")
        print(f"Wrote combined features: {combined_output}")
    else:
        print(f"Wrote limited probability features: {prob_output}")


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
