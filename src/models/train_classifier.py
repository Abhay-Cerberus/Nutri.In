"""PyTorch + timm classifier training pipeline for Stage 3 (ResNet-50, ConvNeXt-Small, MobileNetV3)."""

import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.models.dataset import (
    ManifestImageDataset,
    build_khana_transforms,
    compute_capped_class_weights,
    read_split_manifest,
)


def create_classifier_model(model_name: str, num_classes: int, pretrained: bool = True):
    """Instantiate a timm image classification backbone with the target classifier head."""
    import timm

    return timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)


def split_backbone_and_head_params(model) -> Tuple[List[Any], List[Any]]:
    """Separate classifier head parameters from backbone parameters for differential learning rates."""
    classifier = model.get_classifier()
    head_param_ids = {id(p) for p in classifier.parameters()}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) in head_param_ids]
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids]
    return backbone_params, head_params


def compute_topk_correct(logits, targets, topk: Tuple[int, ...] = (1, 5)) -> Dict[int, int]:
    """Count exact top-k matches in a batch."""
    import torch

    max_k = min(max(topk), logits.shape[1])
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(targets.view(1, -1).expand_as(pred))
    return {k: int(correct[: min(k, max_k)].reshape(-1).float().sum().item()) for k in topk}


def _set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _progress_iter(loader, desc: str):
    try:
        from tqdm import tqdm

        return tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    except ImportError:
        return loader


def run_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    is_train: bool,
    use_amp: bool,
    desc: str = "",
    max_batches: int = 0,
) -> Dict[str, float]:
    """Execute one training or validation epoch and return loss, top1, and top5."""
    import torch

    model.train(is_train)
    total_loss = 0.0
    total_samples = 0
    top1_hits = 0
    top5_hits = 0

    iterator = _progress_iter(loader, desc=desc) if desc else loader
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch_idx, (images, targets) in enumerate(iterator, start=1):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            if is_train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            hits = compute_topk_correct(logits, targets, topk=(1, 5))
            top1_hits += hits[1]
            top5_hits += hits[5]
            if desc and hasattr(iterator, "set_postfix") and (batch_idx == 1 or batch_idx % 20 == 0):
                iterator.set_postfix(loss=f"{total_loss / total_samples:.3f}", top1=f"{top1_hits / total_samples:.3f}")
            if max_batches > 0 and batch_idx >= max_batches:
                break

    denom = max(1, total_samples)
    return {
        "loss": round(total_loss / denom, 4),
        "top1": round(top1_hits / denom, 4),
        "top5": round(top5_hits / denom, 4),
    }


def train(args: argparse.Namespace) -> Dict[str, Any]:
    """Train a Stage 3 classifier and save the best checkpoint + history JSON."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    with open(args.classes_json, "r", encoding="utf-8") as f:
        class_cfg = json.load(f)
    num_classes = int(class_cfg["num_classes"])

    train_tf = build_khana_transforms(args.image_size, is_train=True)
    eval_tf = build_khana_transforms(args.image_size, is_train=False)

    print(f"Using device={device} | amp={use_amp} | num_workers={args.num_workers}", flush=True)

    train_ds = ManifestImageDataset(args.train_csv, args.khana_root, transform=train_tf)
    val_ds = ManifestImageDataset(args.val_csv, args.khana_root, transform=eval_tf)
    print(f"Loaded manifests: train={len(train_ds)} val={len(val_ds)} images across {num_classes} classes", flush=True)

    persist = args.num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=persist,
    )

    print(f"Building model {args.model} (pretrained={not args.no_pretrained})...", flush=True)
    model = create_classifier_model(args.model, num_classes=num_classes, pretrained=not args.no_pretrained).to(device)
    print("Model ready. Starting training (first batch on Windows spawns DataLoader workers & compiles CUDA kernels)...", flush=True)
    backbone_params, head_params = split_backbone_and_head_params(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    weight_tensor = None
    if args.class_weighted_loss:
        labels = [int(row["label_idx"]) for row in read_split_manifest(args.train_csv)]
        weights = compute_capped_class_weights(labels, num_classes=num_classes)
        weight_tensor = torch.tensor(weights, dtype=torch.float32, device=device)

    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    scaler = torch.amp.GradScaler(enabled=use_amp)

    wandb_run = None
    if args.wandb:
        import wandb

        wandb_run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))

    os.makedirs(args.out_dir, exist_ok=True)
    best_val_top1 = -1.0
    history: List[Dict[str, Any]] = []
    ckpt_path = os.path.join(args.out_dir, f"{args.run_name}_best.pt")

    max_batches = getattr(args, "max_batches", 0)
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        tr_metrics = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, is_train=True, use_amp=use_amp,
            desc=f"Train {epoch:02d}/{args.epochs}", max_batches=max_batches,
        )
        va_metrics = run_epoch(
            model, val_loader, criterion, optimizer, scaler, device, is_train=False, use_amp=use_amp,
            desc=f"Val   {epoch:02d}/{args.epochs}", max_batches=max_batches,
        )
        scheduler.step()
        elapsed = round(time.perf_counter() - t0, 1)

        epoch_log = {
            "epoch": epoch,
            "elapsed_sec": elapsed,
            "train": tr_metrics,
            "val": va_metrics,
        }
        history.append(epoch_log)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed}s) | "
            f"train loss={tr_metrics['loss']:.4f} top1={tr_metrics['top1']:.4f} | "
            f"val loss={va_metrics['loss']:.4f} top1={va_metrics['top1']:.4f} top5={va_metrics['top5']:.4f}"
        )
        if wandb_run is not None:
            wandb_run.log({
                "epoch": epoch,
                "train/loss": tr_metrics["loss"],
                "train/top1": tr_metrics["top1"],
                "val/loss": va_metrics["loss"],
                "val/top1": va_metrics["top1"],
                "val/top5": va_metrics["top5"],
            })

        if va_metrics["top1"] > best_val_top1:
            best_val_top1 = va_metrics["top1"]
            torch.save(
                {
                    "model_name": args.model,
                    "num_classes": num_classes,
                    "image_size": args.image_size,
                    "classes": class_cfg["classes"],
                    "epoch": epoch,
                    "val_top1": best_val_top1,
                    "val_top5": va_metrics["top5"],
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    summary = {
        "run_name": args.run_name,
        "model": args.model,
        "best_val_top1": best_val_top1,
        "checkpoint": ckpt_path,
        "history": history,
    }
    history_path = os.path.join(args.out_dir, f"{args.run_name}_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    if wandb_run is not None:
        wandb_run.finish()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage 3 dish recognition model.")
    parser.add_argument("--model", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--run-name", default="convnext_small_khana30")
    parser.add_argument("--khana-root", default=os.path.join("data", "raw", "khana", "dataset", "khana"))
    parser.add_argument("--train-csv", default=os.path.join("data", "splits", "khana_30_train.csv"))
    parser.add_argument("--val-csv", default=os.path.join("data", "splits", "khana_30_val.csv"))
    parser.add_argument("--classes-json", default=os.path.join("configs", "khana_30_classes.json"))
    parser.add_argument("--out-dir", default="weights")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    parser.add_argument("--max-batches", type=int, default=0, help="Optional cap per epoch for quick smoke checks (0 = all).")
    parser.add_argument("--class-weighted-loss", action="store_true", default=True)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", default="nutri-in")
    args = parser.parse_args()
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

