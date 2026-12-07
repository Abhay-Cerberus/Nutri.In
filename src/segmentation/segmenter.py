"""Stage 4 Segmentation: DeepLabV3 / U-Net food mask fine-tuning and GrabCut IoU benchmark."""

import argparse
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.models.dataset import load_rgb_image, read_split_manifest
from src.segmentation.geometry import grabcut_segment_food


def compute_binary_iou(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Compute Intersection-over-Union between two binary masks."""
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    union = np.logical_or(pred, true).sum()
    if union == 0:
        return 1.0
    inter = np.logical_and(pred, true).sum()
    return float(inter / union)


def compute_binary_dice(pred_mask: np.ndarray, true_mask: np.ndarray) -> float:
    """Compute Dice coefficient between two binary masks."""
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)
    denom = pred.sum() + true.sum()
    if denom == 0:
        return 1.0
    inter = np.logical_and(pred, true).sum()
    return float(2.0 * inter / denom)


def evaluate_mask_predictions(pred_masks: Sequence[np.ndarray], true_masks: Sequence[np.ndarray]) -> Dict[str, float]:
    """Compute mean IoU and mean Dice across a dataset of binary masks."""
    if not pred_masks or len(pred_masks) != len(true_masks):
        raise ValueError("pred_masks and true_masks must be non-empty and equal length")
    ious = [compute_binary_iou(p, t) for p, t in zip(pred_masks, true_masks)]
    dices = [compute_binary_dice(p, t) for p, t in zip(pred_masks, true_masks)]
    return {
        "n": len(ious),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
    }


def create_segmentation_model(arch: str = "deeplabv3_mobilenet", encoder: str = "mobilenet_v2", num_classes: int = 2):
    """Build a food segmentation model using segmentation_models_pytorch U-Net or torchvision DeepLabV3."""
    if arch == "unet":
        import segmentation_models_pytorch as smp

        return smp.Unet(encoder_name=encoder, encoder_weights="imagenet", in_channels=3, classes=num_classes)

    from torchvision.models.segmentation import DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large
    import torch.nn as nn

    model = deeplabv3_mobilenet_v3_large(weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)
    if model.aux_classifier is not None:
        model.aux_classifier[4] = nn.Conv2d(10, num_classes, kernel_size=1)
    return model


class FoodMaskDataset:
    """Dataset yielding resized RGB tensor and binary mask tensor for Stage 4 segmentation."""

    def __init__(self, manifest_csv: str, images_dir: str, masks_dir: str, image_size: int = 256) -> None:
        self.rows = read_split_manifest(manifest_csv)
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        import torch
        from torchvision import transforms

        row = self.rows[idx]
        stem = os.path.splitext(row["filename"])[0]
        img = load_rgb_image(os.path.join(self.images_dir, row["filename"])).resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask_path = os.path.join(self.masks_dir, f"{stem}.png")
        with Image.open(mask_path) as m_img:
            m_resized = m_img.convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
            mask_arr = (np.asarray(m_resized) > 0).astype(np.int64)

        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        return tf(img), torch.from_numpy(mask_arr)


def benchmark_grabcut_on_masks(manifest_csv: str, images_dir: str, masks_dir: str, image_size: int = 256) -> Dict[str, float]:
    """Measure GrabCut zero-training IoU baseline against human-annotated masks."""
    rows = read_split_manifest(manifest_csv)
    preds, truths = [], []
    for row in rows:
        stem = os.path.splitext(row["filename"])[0]
        rgb = np.asarray(
            load_rgb_image(os.path.join(images_dir, row["filename"])).resize((image_size, image_size)),
            dtype=np.uint8,
        )
        with Image.open(os.path.join(masks_dir, f"{stem}.png")) as m_img:
            truth = (np.asarray(m_img.convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)) > 0).astype(np.uint8)
        preds.append(grabcut_segment_food(rgb))
        truths.append(truth)
    return evaluate_mask_predictions(preds, truths)


def train_segmenter(args: argparse.Namespace) -> Dict[str, Any]:
    """Fine-tune U-Net/DeepLabV3 on food masks and compare IoU against GrabCut baseline."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    train_ds = FoodMaskDataset(args.train_csv, args.images_dir, args.masks_dir, args.image_size)
    val_ds = FoodMaskDataset(args.val_csv, args.images_dir, args.masks_dir, args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = create_segmentation_model(args.arch, encoder=args.encoder, num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.out_dir, exist_ok=True)
    best_iou = -1.0
    ckpt_path = os.path.join(args.out_dir, f"segmenter_{args.arch}_best.pt")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(imgs)
            logits = out["out"] if isinstance(out, dict) else out
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        model.eval()
        pred_masks, true_masks = [], []
        with torch.no_grad():
            for imgs, masks in val_loader:
                out = model(imgs.to(device))
                logits = out["out"] if isinstance(out, dict) else out
                preds = logits.argmax(dim=1).cpu().numpy()
                trues = masks.numpy()
                pred_masks.extend(preds)
                true_masks.extend(trues)
        metrics = evaluate_mask_predictions(pred_masks, true_masks)
        print(f"Epoch {epoch:02d}/{args.epochs} | Val mIoU={metrics['mean_iou']:.4f} | mDice={metrics['mean_dice']:.4f}")
        if metrics["mean_iou"] > best_iou:
            best_iou = metrics["mean_iou"]
            torch.save({"arch": args.arch, "state_dict": model.state_dict(), "val_iou": best_iou}, ckpt_path)

    grabcut_metrics = benchmark_grabcut_on_masks(args.val_csv, args.images_dir, args.masks_dir, args.image_size)
    return {"best_val_iou": best_iou, "grabcut_val": grabcut_metrics, "checkpoint": ckpt_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate Stage 4 segmentation model vs GrabCut.")
    parser.add_argument("--arch", choices=["deeplabv3_mobilenet", "unet"], default="deeplabv3_mobilenet")
    parser.add_argument("--encoder", default="mobilenet_v2")
    parser.add_argument("--train-csv", default=os.path.join("data", "splits", "weighed_train.csv"))
    parser.add_argument("--val-csv", default=os.path.join("data", "splits", "weighed_val.csv"))
    parser.add_argument("--images-dir", default=os.path.join("data", "raw", "weighed_photos"))
    parser.add_argument("--masks-dir", default=os.path.join("data", "processed", "masks"))
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train_segmenter(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
