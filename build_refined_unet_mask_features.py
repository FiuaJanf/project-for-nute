"""Build threshold + refined U-Net mask handcrafted features.

The classmate feature wrapper uses the raw thresholded U-Net mask after a small
opening operation. This script tests a stricter post-processing route: constrain
the U-Net mask by the traditional black-background leaf mask, then compute the
same handcrafted features under the refined mask.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from corn_nitrogen_ai import features as base_features


CLASSMATE_DIR = Path("classmate") / "课程新模型" / "课程新模型"
if str(CLASSMATE_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(CLASSMATE_DIR.resolve()))

from modules.unet import UNet  # noqa: E402


DEFAULT_SOURCE_FEATURES = "outputs/unet_feature_cache/threshold_plus_unet_continued_t052_s256_features.csv"
DEFAULT_WEIGHTS = "outputs/classmate_unet_weights_continued_lr3e4_e8/best_unet.pt"
DEFAULT_OUTPUT = "outputs/unet_feature_cache/threshold_plus_unet_refined_intersect_t052_s256_features.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-features", default=DEFAULT_SOURCE_FEATURES)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=0.52)
    parser.add_argument("--input-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--mode",
        choices=["plain", "intersect_threshold", "union_threshold"],
        default="intersect_threshold",
    )
    parser.add_argument(
        "--threshold-dilate",
        type=int,
        default=5,
        help="Dilate threshold mask by this many pixels before intersection.",
    )
    parser.add_argument(
        "--largest-components",
        type=int,
        default=0,
        help="Keep only the N largest refined U-Net connected components. 0 disables it.",
    )
    return parser


def prefix_features(features: dict[str, float], prefix: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in features.items():
        if key.startswith("f_"):
            out[f"f_{prefix}_{key[2:]}"] = value
        else:
            out[f"f_{prefix}_{key}"] = value
    return out


def extract_manual_features(bgr: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    mask_bool = mask > 0
    features: dict[str, float] = {}
    features.update(base_features._shape_features(mask))
    features.update(base_features._color_features(bgr, mask_bool))
    features.update(base_features._texture_features(bgr, mask))
    features.update(base_features._spatial_segment_features(bgr, mask))
    return features


def load_model(weights: str | Path, device: torch.device) -> UNet:
    model = UNet(in_channels=3, out_channels=1, depth=3, base_filters=32).to(device)
    state_dict = torch.load(weights, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def keep_largest_components(mask: np.ndarray, n_components: int) -> np.ndarray:
    if n_components <= 0:
        return mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if num_labels <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_labels = np.argsort(areas)[-n_components:] + 1
    kept = np.isin(labels, keep_labels).astype(np.uint8) * 255
    return kept


def refined_unet_mask(
    bgr: np.ndarray,
    prob_small: np.ndarray,
    threshold_mask: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    height, width = bgr.shape[:2]
    prob = cv2.resize(prob_small.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    unet_mask = (prob > float(args.threshold)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    unet_mask = cv2.morphologyEx(unet_mask, cv2.MORPH_OPEN, kernel)
    unet_mask = cv2.morphologyEx(unet_mask, cv2.MORPH_CLOSE, kernel)

    threshold_bool = threshold_mask > 0
    if int(args.threshold_dilate) > 0:
        dilate_kernel = np.ones((int(args.threshold_dilate), int(args.threshold_dilate)), np.uint8)
        threshold_bool = cv2.dilate(threshold_bool.astype(np.uint8), dilate_kernel) > 0

    if args.mode == "intersect_threshold":
        unet_mask = np.where(threshold_bool, unet_mask, 0).astype(np.uint8)
    elif args.mode == "union_threshold":
        unet_mask = np.where(threshold_bool | (unet_mask > 0), 255, 0).astype(np.uint8)

    unet_mask = cv2.morphologyEx(unet_mask, cv2.MORPH_CLOSE, kernel)
    unet_mask = keep_largest_components(unet_mask, int(args.largest_components))
    return unet_mask


def run(args: argparse.Namespace) -> None:
    source = pd.read_csv(args.source_features, usecols=["image_path"])
    image_paths = source["image_path"].dropna().drop_duplicates().tolist()
    if args.limit is not None:
        image_paths = image_paths[: int(args.limit)]

    device = torch.device(args.device)
    model = load_model(args.weights, device)
    rows: list[dict[str, float | str]] = []
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    for start in range(0, len(image_paths), int(args.batch_size)):
        batch_paths = image_paths[start : start + int(args.batch_size)]
        bgr_images = [base_features.imread_any(path) for path in batch_paths]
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
            threshold_mask = base_features.make_leaf_mask(bgr)
            row = extract_manual_features(bgr, threshold_mask)
            unet_mask = refined_unet_mask(bgr, prob_small, threshold_mask, args)
            row.update(prefix_features(extract_manual_features(bgr, unet_mask), "unet"))
            row["image_path"] = str(image_path).replace("\\", "/")
            rows.append(row)
        print(f"Processed {min(start + len(batch_paths), len(image_paths))}/{len(image_paths)} images", flush=True)

    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Wrote refined U-Net features: {output}")


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
