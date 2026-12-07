"""Dataset loaders and image-opening helpers for extensionless Khana and Stage 2 datasets."""

import csv
import os
from collections import Counter
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image, ImageOps


def load_rgb_image(image_path: str) -> Image.Image:
    """Open an image (including extensionless files and palette PNGs) safely as RGB."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("P", "RGBA", "LA") or ("transparency" in img.info):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[3])
            return background
        return img.convert("RGB")


def read_split_manifest(csv_path: str) -> List[Dict[str, Any]]:
    """Read a split CSV manifest produced by prepare_khana_splits or split_weighed_photos."""
    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        filtered = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(filtered)
        for row in reader:
            rows.append(dict(row))
    return rows


def compute_capped_class_weights(label_indices: List[int], num_classes: int, max_weight: float = 5.0) -> List[float]:
    """Compute inverse-frequency weights normalized to mean 1.0 and capped at max_weight."""
    counts = Counter(label_indices)
    total = len(label_indices)
    raw = []
    for idx in range(num_classes):
        cnt = counts.get(idx, 1)
        raw.append(total / (num_classes * cnt))
    mean_w = sum(raw) / len(raw) if raw else 1.0
    normalized = [min(max_weight, w / mean_w) for w in raw]
    return normalized


def build_khana_transforms(image_size: int = 224, is_train: bool = True, color_jitter: float = 0.2, grayscale_p: float = 0.1):
    """Build Stage 3 torchvision transforms per ExplainedPlan.md."""
    from torchvision import transforms

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if is_train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=0.05),
            transforms.RandomGrayscale(p=grayscale_p),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize(int(round(image_size * 256 / 224))),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class ManifestImageDataset:
    """PyTorch-compatible Dataset reading image paths and labels from a split CSV manifest."""

    def __init__(
        self,
        manifest_csv: str,
        root_dir: str,
        transform: Optional[Callable] = None,
        path_col: str = "rel_path",
        label_col: str = "label_idx",
    ) -> None:
        self.root_dir = root_dir
        self.transform = transform
        self.samples: List[Tuple[str, int, str]] = []
        for row in read_split_manifest(manifest_csv):
            rel = row[path_col]
            label = int(row[label_col])
            dish_id = row.get("dish_id", row.get("khana_class", ""))
            self.samples.append((os.path.join(root_dir, rel), label, dish_id))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        path, label, _ = self.samples[index]
        image = load_rgb_image(path)
        if self.transform is not None:
            image = self.transform(image)
        return image, label

