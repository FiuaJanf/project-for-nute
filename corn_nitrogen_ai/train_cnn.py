"""Train an image-only CNN regression baseline.

This is the deep-learning counterpart of the hand-crafted feature baseline.
It writes the same kind of experiment artifacts: metrics, predictions,
run_summary.json, training curves, and prediction scatter plots.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .features import make_leaf_mask
from .metadata import build_metadata


def read_rgb_array(path: str | Path, image_mode: str = "raw") -> np.ndarray:
    """Read an RGB image and optionally crop/mask the leaf foreground."""
    data = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Failed to read image: {path}")

    if image_mode in {"masked", "crop"}:
        mask = make_leaf_mask(bgr)
        if image_mode == "masked":
            bgr = cv2.bitwise_and(bgr, bgr, mask=mask)
        elif image_mode == "crop":
            coords = cv2.findNonZero(mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                pad = max(8, int(0.04 * max(w, h)))
                x0 = max(0, x - pad)
                y0 = max(0, y - pad)
                x1 = min(bgr.shape[1], x + w + pad)
                y1 = min(bgr.shape[0], y + h + pad)
                bgr = bgr[y0:y1, x0:x1]

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class CornImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        transform=None,
        image_mode: str = "raw",
    ):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.image_mode = image_mode

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        image = Image.fromarray(read_rgb_array(row["image_path"], self.image_mode))
        if self.transform:
            image = self.transform(image)
        target = torch.tensor(float(row["target"]), dtype=torch.float32)
        return image, target, idx


class TinyCNN(nn.Module):
    """Small CPU-friendly CNN for quick baselines."""

    def __init__(self, dropout: float = 0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(96, 160, kernel_size=3, padding=1),
            nn.BatchNorm2d(160),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.regressor(self.features(x))


def make_model(name: str, pretrained: bool = False, dropout: float = 0.25) -> nn.Module:
    if name == "tiny_cnn":
        return TinyCNN(dropout=dropout)

    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
        return model

    if name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, 1)
        return model

    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", default="image")
    parser.add_argument("--phenotype-file", default=None)
    parser.add_argument("--target", default=None)
    parser.add_argument("--output-dir", default="outputs/cnn")
    parser.add_argument("--view", default="R1")
    parser.add_argument("--plant", default="1")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--group-col", default="group_plot_rep_n")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--split-csv", default=None, help="CSV with a fold column containing train/val/test.")
    parser.add_argument("--fold-id", default="fold_1", help="Fold column to use from --split-csv.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument(
        "--model",
        choices=["tiny_cnn", "resnet18", "mobilenet_v3_small", "efficientnet_b0"],
        default="tiny_cnn",
    )
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--image-mode", choices=["raw", "masked", "crop"], default="raw")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_metadata(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()
    if args.view.lower() != "all":
        out = out[out["view"].astype(str).str.upper() == args.view.upper()]
    if args.plant.lower() != "all":
        out = out[out["plant"].astype(str) == str(args.plant)]
    if args.limit and args.limit > 0:
        out = out.sample(n=min(args.limit, len(out)), random_state=args.seed)
    return out.reset_index(drop=True)


def indices_from_split_file(
    df: pd.DataFrame,
    split_csv: str | Path,
    fold_id: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_df = pd.read_csv(split_csv)
    required = {"image_path", fold_id}
    missing = required.difference(split_df.columns)
    if missing:
        raise ValueError(f"Split file is missing columns: {sorted(missing)}")

    split_map = split_df[["image_path", fold_id]].copy()
    split_map["image_path"] = split_map["image_path"].astype(str).str.replace("\\", "/", regex=False)
    split_map = split_map.rename(columns={fold_id: "_split"})

    merged = df.copy()
    merged["image_path"] = merged["image_path"].astype(str).str.replace("\\", "/", regex=False)
    merged = merged.merge(split_map, on="image_path", how="left", validate="one_to_one")
    if merged["_split"].isna().any():
        missing_count = int(merged["_split"].isna().sum())
        raise ValueError(f"{missing_count} rows are missing split labels from {split_csv}")

    split_values = set(merged["_split"].astype(str))
    expected = {"train", "val", "test"}
    if not split_values.issubset(expected):
        raise ValueError(f"Unexpected split labels: {sorted(split_values.difference(expected))}")

    train_idx = merged.index[merged["_split"] == "train"].to_numpy()
    val_idx = merged.index[merged["_split"] == "val"].to_numpy()
    test_idx = merged.index[merged["_split"] == "test"].to_numpy()
    if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
        raise ValueError(
            f"Split {fold_id} must contain non-empty train/val/test. "
            f"Got train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
        )
    return train_idx, val_idx, test_idx


def split_indices(df: pd.DataFrame, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if args.split_csv:
        return indices_from_split_file(df, args.split_csv, args.fold_id)

    indices = np.arange(len(df))
    if args.split == "random":
        stratify = df["nitrogen"] if "nitrogen" in df.columns else None
        train_idx, val_idx = train_test_split(
            indices,
            test_size=args.test_size,
            random_state=args.seed,
            stratify=stratify,
        )
        return np.array(train_idx), np.array(val_idx), np.array(val_idx)

    if args.group_col not in df.columns:
        raise ValueError(f"Group column not found: {args.group_col}")
    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(df, groups=df[args.group_col]))
    return train_idx, val_idx, val_idx


def make_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, val_tf


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    target_mean: float,
    target_std: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_pred, idxs = [], [], []
    with torch.no_grad():
        for images, targets, batch_idxs in loader:
            outputs = model(images.to(device)).cpu().view(-1).numpy()
            pred = outputs * target_std + target_mean
            y_pred.extend(pred.tolist())
            y_true.extend(targets.numpy().tolist())
            idxs.extend(batch_idxs.numpy().tolist())
    return np.array(y_true), np.array(y_pred), np.array(idxs)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_history(history: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(7, 4))
    plt.plot(history["epoch"], history["train_loss"], label="train loss")
    plt.plot(history["epoch"], history["val_rmse"], label="val RMSE")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_predictions(pred_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(6, 6))
    y_true = pred_df["y_true"].to_numpy()
    y_pred = pred_df["y_pred"].to_numpy()
    plt.scatter(y_true, y_pred, s=18, alpha=0.75)
    lo = min(float(np.min(y_true)), float(np.min(y_pred)))
    hi = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("Measured target")
    plt.ylabel("Predicted target")
    plt.title("CNN prediction")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def run(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df, target_col = build_metadata(args.image_root, args.phenotype_file, args.target)
    df = filter_metadata(df, args)
    if len(df) < 20:
        raise ValueError(f"Too few CNN rows after filtering: {len(df)}")
    df.to_csv(output_dir / "metadata.csv", index=False, encoding="utf-8-sig")

    train_idx, val_idx, test_idx = split_indices(df, args)
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    target_mean = float(train_df["target"].mean())
    target_std = float(train_df["target"].std(ddof=0))
    if target_std <= 1e-8:
        target_std = 1.0

    train_tf, val_tf = make_transforms(args.image_size)
    train_loader = DataLoader(
        CornImageDataset(train_df, train_tf, args.image_mode),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        CornImageDataset(val_df, val_tf, args.image_mode),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        CornImageDataset(test_df, val_tf, args.image_mode),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(args.model, args.pretrained, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.HuberLoss()

    best_rmse = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history_rows = []
    best_path = output_dir / "best_cnn.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, targets, _ in train_loader:
            images = images.to(device)
            targets_norm = ((targets.to(device).view(-1, 1) - target_mean) / target_std).float()
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets_norm)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))

        y_true, y_pred, _ = evaluate_loader(model, val_loader, device, target_mean, target_std)
        val_metrics = regression_metrics(y_true, y_pred)
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
        }
        history_rows.append(row)
        print(row)

        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            best_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "target_mean": target_mean,
                    "target_std": target_std,
                    "args": vars(args),
                    "target_column": str(target_col),
                },
                best_path,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    y_val_true, y_val_pred, _ = evaluate_loader(model, val_loader, device, target_mean, target_std)
    final_val_metrics = regression_metrics(y_val_true, y_val_pred)
    y_true, y_pred, test_order = evaluate_loader(model, test_loader, device, target_mean, target_std)
    final_metrics = regression_metrics(y_true, y_pred)

    history = pd.DataFrame(history_rows)
    history.to_csv(output_dir / "history.csv", index=False, encoding="utf-8-sig")
    plot_history(history, output_dir / "training_curve.png")

    pred_df = test_df.iloc[test_order][
        ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant", "variety"]
        if "variety" in test_df.columns
        else ["sample_id", "image_path", "plot_id", "rep", "nitrogen", "view", "plant"]
    ].copy()
    pred_df["model"] = args.model
    pred_df["y_true"] = y_true
    pred_df["y_pred"] = y_pred
    pred_df["residual"] = pred_df["y_pred"] - pred_df["y_true"]
    pred_df.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    plot_predictions(pred_df, output_dir / "pred_vs_true.png")

    metrics = pd.DataFrame(
        [
            {
                "model": args.model,
                "split": "val",
                **final_val_metrics,
            },
            {
                "model": args.model,
                "split": "test",
                **final_metrics,
            }
        ]
    )
    metrics.to_csv(output_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    summary = {
        "target_column": str(target_col),
        "rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "split": args.split,
        "split_csv": str(args.split_csv) if args.split_csv else None,
        "fold_id": args.fold_id if args.split_csv else None,
        "selection_split": "val",
        "group_col": args.group_col if args.split == "group" else None,
        "model": args.model,
        "image_mode": args.image_mode,
        "image_size": args.image_size,
        "best_epoch": int(best_epoch),
        "best_test_rmse": float(final_metrics["rmse"]),
        "best_test_mae": float(final_metrics["mae"]),
        "best_test_r2": float(final_metrics["r2"]),
        "device": str(device),
        "checkpoint": str(best_path),
    }
    with open(output_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
