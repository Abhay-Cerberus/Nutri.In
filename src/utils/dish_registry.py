"""Canonical dish registry linking SCOPE.md frozen dishes, Khana classes, and portion metadata."""

import csv
import os
from typing import Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
METADATA_FILE = os.path.join(PROJECT_ROOT, "recipes", "dish_portions_metadata.csv")
KHANA_LABELS_FILE = os.path.join(PROJECT_ROOT, "data", "raw", "khana", "labels.txt")


def load_dish_metadata(filepath: str = METADATA_FILE) -> Dict[str, Dict]:
    """Load the 30 frozen dish metadata rows keyed by dish_id."""
    metadata: Dict[str, Dict] = {}
    with open(filepath, "r", encoding="utf-8", newline="") as f:
        rows = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(rows)
        for row in reader:
            dish_id = row["dish_id"].strip()
            metadata[dish_id] = {
                "dish_id": dish_id,
                "khana_class": row["khana_class"].strip(),
                "portion_category": row["portion_category"].strip(),
                "height_prior_cm": float(row["height_prior_cm"]),
                "height_min_cm": float(row["height_min_cm"]),
                "height_max_cm": float(row["height_max_cm"]),
                "density_g_per_cm3": float(row["density_g_per_cm3"]),
                "density_status": row["density_status"].strip(),
            }
    return metadata


def get_frozen_dish_ids(filepath: str = METADATA_FILE) -> List[str]:
    """Return ordered list of the 30 frozen dish_ids."""
    return list(load_dish_metadata(filepath).keys())


def khana_to_dish_id_map(filepath: str = METADATA_FILE) -> Dict[str, str]:
    """Map Khana folder/class names -> Nutri.In dish_id."""
    return {meta["khana_class"]: dish_id for dish_id, meta in load_dish_metadata(filepath).items()}


def dish_id_to_khana_map(filepath: str = METADATA_FILE) -> Dict[str, str]:
    """Map Nutri.In dish_id -> Khana folder/class name."""
    return {dish_id: meta["khana_class"] for dish_id, meta in load_dish_metadata(filepath).items()}


def load_khana_all_classes(labels_path: str = KHANA_LABELS_FILE) -> List[str]:
    """Load the 80 Khana dataset class names in canonical order."""
    with open(labels_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

