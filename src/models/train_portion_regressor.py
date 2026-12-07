"""Stage 4 Portion Regressor training script (frozen ConvNeXt features + dish one-hot, Huber loss)."""

import argparse
import csv
import json
import os
from typing import Any, Dict, List

from src.models.dataset import build_khana_transforms, load_rgb_image, read_split_manifest
from src.models.portion_regressor import create_portion_regressor
from src.utils.dish_registry import get_frozen_dish_ids


class WeighedPortionDataset:
    """Dataset returning transformed image tensor, dish_idx, true_cooked_grams, and image_id."""

    def __init__(self, manifest_csv: str, images_dir: str, transform, dish_to_idx: Dict[str, int]) -> None:
        self.rows = read_split_manifest(manifest_csv)
        self.images_dir = images_dir
        self.transform = transform
        self.dish_to_idx = dish_to_idx

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = load_rgb_image(os.path.join(self.images_dir, row["filename"]))
        tensor = self.transform(img)
        dish_idx = self.dish_to_idx[row["dish_id"]]
        grams = float(row["true_cooked_grams"])
        return tensor, dish_idx, grams, row["image_id"], row["dish_id"]


def train_regressor(args: argparse.Namespace) -> Dict[str, Any]:
    """Train portion regressor with Huber loss and export validation predictions."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dish_ids = get_frozen_dish_ids()
    dish_to_idx = {d: i for i, d in enumerate(dish_ids)}

    train_tf = build_khana_transforms(args.image_size, is_train=True)
    eval_tf = build_khana_transforms(args.image_size, is_train=False)

    train_ds = WeighedPortionDataset(args.train_csv, args.images_dir, train_tf, dish_to_idx)
    val_ds = WeighedPortionDataset(args.val_csv, args.images_dir, eval_tf, dish_to_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = create_portion_regressor(
        num_dishes=len(dish_ids),
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
    ).to(device)

    optimizer = torch.optim.AdamW(model.head.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=args.huber_delta)

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, f"{args.run_name}_best.pt")
    best_mae = float("inf")
    best_preds: List[Dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        for imgs, d_idx, grams, _, _ in train_loader:
            imgs = imgs.to(device)
            d_idx = d_idx.to(device)
            targets = grams.float().to(device)
            optimizer.zero_grad(set_to_none=True)
            preds = model(imgs, d_idx)
            loss = criterion(preds, targets)
            loss.backward()
            optimizer.step()

        model.eval()
        abs_errs = []
        val_rows: List[Dict[str, Any]] = []
        with torch.no_grad():
            for imgs, d_idx, grams, img_ids, d_ids in val_loader:
                preds = model(imgs.to(device), d_idx.to(device)).cpu().tolist()
                for img_id, d_id, t_g, p_g in zip(img_ids, d_ids, grams.tolist(), preds):
                    p_clamped = max(1.0, float(p_g))
                    abs_errs.append(abs(p_clamped - float(t_g)))
                    val_rows.append({
                        "image_id": img_id,
                        "dish_id": d_id,
                        "true_grams": round(float(t_g), 1),
                        "regression_g": round(p_clamped, 1),
                    })
        mae = sum(abs_errs) / max(1, len(abs_errs))
        print(f"Epoch {epoch:02d}/{args.epochs} | Val Portion MAE: {mae:.2f} g")
        if mae < best_mae:
            best_mae = mae
            best_preds = val_rows
            torch.save(
                {"backbone": args.backbone, "dish_ids": dish_ids, "val_mae_g": best_mae, "state_dict": model.state_dict()},
                ckpt_path,
            )

    preds_out = os.path.join("data", "processed", f"{args.run_name}_val_preds.csv")
    os.makedirs(os.path.dirname(preds_out), exist_ok=True)
    with open(preds_out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "dish_id", "true_grams", "regression_g"])
        writer.writeheader()
        writer.writerows(best_preds)

    return {"best_val_mae_g": round(best_mae, 2), "checkpoint": ckpt_path, "val_preds_csv": preds_out}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage 4 ConvNeXt portion regressor.")
    parser.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--run-name", default="portion_regressor_convnext")
    parser.add_argument("--train-csv", default=os.path.join("data", "splits", "weighed_train.csv"))
    parser.add_argument("--val-csv", default=os.path.join("data", "splits", "weighed_val.csv"))
    parser.add_argument("--images-dir", default=os.path.join("data", "raw", "weighed_photos"))
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--huber-delta", type=float, default=25.0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(train_regressor(args), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
