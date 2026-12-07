"""Audit the local Khana dataset, screen hidden/corrupt files, and create stratified splits."""

import argparse
import csv
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.utils.dish_registry import khana_to_dish_id_map, load_dish_metadata, load_khana_all_classes

DEFAULT_KHANA_DIR = os.path.join("data", "raw", "khana", "dataset", "khana")


def _inspect_image(args: Tuple[str, str]) -> Dict[str, Any]:
    """Validate one image file and return metadata without keeping pixels in memory."""
    rel_path, abs_path = args
    try:
        if os.path.getsize(abs_path) == 0:
            return {"ok": False, "rel_path": rel_path, "error": "zero_byte_file"}
        with Image.open(abs_path) as img:
            fmt = img.format
            mode = img.mode
            width, height = img.size
            img.verify()
        if width <= 0 or height <= 0:
            return {"ok": False, "rel_path": rel_path, "error": f"invalid_dimensions_{width}x{height}"}
        return {
            "ok": True,
            "rel_path": rel_path,
            "format": fmt or "UNKNOWN",
            "mode": mode or "UNKNOWN",
            "width": int(width),
            "height": int(height),
        }
    except Exception as exc:
        return {"ok": False, "rel_path": rel_path, "error": str(exc)}


def _allocate_3way(n: int, ratios: Tuple[float, float, float]) -> Tuple[int, int, int]:
    """Allocate integer train/val/test counts summing to n via largest-remainder rounding."""
    total = sum(ratios)
    norm = [r / total for r in ratios]
    raw = [n * r for r in norm]
    floored = [int(x) for x in raw]
    rem = n - sum(floored)
    for idx in sorted(range(3), key=lambda i: raw[i] - floored[i], reverse=True)[:rem]:
        floored[idx] += 1
    return floored[0], floored[1], floored[2]


def audit_khana_dataset(
    khana_dir: str = DEFAULT_KHANA_DIR,
    workers: int = 16,
    verify_images: bool = True,
) -> Dict[str, Any]:
    """Scan all Khana folders, filtering AppleDouble hidden files and checking image integrity."""
    all_classes = load_khana_all_classes()
    khana_to_dish = khana_to_dish_id_map()
    if not os.path.isdir(khana_dir):
        raise FileNotFoundError(f"Khana dataset directory not found: {khana_dir}")

    # Inspect top-level hidden junk files too
    top_hidden = [
        entry for entry in os.listdir(khana_dir)
        if entry.startswith(".") and os.path.isfile(os.path.join(khana_dir, entry))
    ]

    valid_records: List[Dict[str, Any]] = []
    corrupt_records: List[Dict[str, Any]] = []
    class_stats: List[Dict[str, Any]] = []
    format_counts: Counter = Counter()
    mode_counts: Counter = Counter()
    total_hidden_junk = len(top_hidden)

    for class_idx_80, class_name in enumerate(all_classes):
        class_dir = os.path.join(khana_dir, class_name)
        if not os.path.isdir(class_dir):
            raise FileNotFoundError(f"Missing expected Khana class directory: {class_dir}")

        entries = sorted(os.listdir(class_dir))
        hidden_files = [f for f in entries if f.startswith(".")]
        candidate_files = [
            f for f in entries
            if not f.startswith(".") and os.path.isfile(os.path.join(class_dir, f))
        ]
        total_hidden_junk += len(hidden_files)

        if verify_images:
            tasks = [(f"{class_name}/{f}", os.path.join(class_dir, f)) for f in candidate_files]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(_inspect_image, tasks))
        else:
            results = [
                {"ok": True, "rel_path": f"{class_name}/{f}", "format": "UNCHECKED", "mode": "UNCHECKED", "width": 0, "height": 0}
                for f in candidate_files
            ]

        class_valid = 0
        class_corrupt = 0
        for res in results:
            if res["ok"]:
                class_valid += 1
                format_counts[res["format"]] += 1
                mode_counts[res["mode"]] += 1
                valid_records.append({
                    "rel_path": res["rel_path"],
                    "khana_class": class_name,
                    "class_idx_80": class_idx_80,
                    "dish_id": khana_to_dish.get(class_name, ""),
                    "format": res["format"],
                    "mode": res["mode"],
                    "width": res["width"],
                    "height": res["height"],
                })
            else:
                class_corrupt += 1
                corrupt_records.append({
                    "rel_path": res["rel_path"],
                    "khana_class": class_name,
                    "error": res["error"],
                })

        class_stats.append({
            "class_idx_80": class_idx_80,
            "khana_class": class_name,
            "in_scope_30": class_name in khana_to_dish,
            "dish_id": khana_to_dish.get(class_name, ""),
            "valid_images": class_valid,
            "hidden_junk_files": len(hidden_files),
            "corrupt_files": class_corrupt,
        })

    scope_30_valid = sum(c["valid_images"] for c in class_stats if c["in_scope_30"])
    scope_30_counts = [c["valid_images"] for c in class_stats if c["in_scope_30"]]
    widths = sorted(r["width"] for r in valid_records if r["width"] > 0)
    heights = sorted(r["height"] for r in valid_records if r["height"] > 0)

    summary = {
        "khana_dir": khana_dir.replace("\\", "/"),
        "total_classes": len(all_classes),
        "in_scope_classes": len(khana_to_dish),
        "total_valid_images_80": len(valid_records),
        "total_valid_images_30": scope_30_valid,
        "hidden_junk_files_skipped": total_hidden_junk,
        "corrupt_files_skipped": len(corrupt_records),
        "formats": dict(format_counts),
        "color_modes": dict(mode_counts),
        "scope_30_min_count": min(scope_30_counts) if scope_30_counts else 0,
        "scope_30_max_count": max(scope_30_counts) if scope_30_counts else 0,
        "scope_30_imbalance_ratio": round(max(scope_30_counts) / min(scope_30_counts), 2) if scope_30_counts else 0.0,
        "median_width_px": widths[len(widths) // 2] if widths else 0,
        "median_height_px": heights[len(heights) // 2] if heights else 0,
        "corrupt_examples": corrupt_records[:25],
    }

    return {
        "summary": summary,
        "class_stats": class_stats,
        "valid_records": valid_records,
        "corrupt_records": corrupt_records,
    }


def build_stratified_khana_splits(
    records: Sequence[Dict[str, Any]],
    ratios: Tuple[float, float, float],
    seed: int = 42,
    class_key: str = "khana_class",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministically stratify records by class_key into train, val, and test lists."""
    rng = random.Random(seed)
    by_class: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_class.setdefault(rec[class_key], []).append(rec)

    train, val, test = [], [], []
    for cls in sorted(by_class.keys()):
        bucket = list(by_class[cls])
        bucket.sort(key=lambda r: r["rel_path"])
        rng.shuffle(bucket)
        n_tr, n_va, n_te = _allocate_3way(len(bucket), ratios)
        train.extend(bucket[:n_tr])
        val.extend(bucket[n_tr:n_tr + n_va])
        test.extend(bucket[n_tr + n_va:n_tr + n_va + n_te])
    return train, val, test


def _write_manifest_csv(filepath: str, rows: Sequence[Dict[str, Any]], label_map: Dict[str, int]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "khana_class", "dish_id", "label_idx"])
        for r in rows:
            writer.writerow([r["rel_path"], r["khana_class"], r["dish_id"], label_map[r["khana_class"]]])


def save_outputs(
    audit: Dict[str, Any],
    processed_dir: str = os.path.join("data", "processed"),
    splits_dir: str = os.path.join("data", "splits"),
    configs_dir: str = "configs",
    seed: int = 42,
    ratios_30: Tuple[float, float, float] = (0.80, 0.10, 0.10),
    ratios_80: Tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> Dict[str, Any]:
    """Write audit summaries, class mapping JSON, and stratified Khana-30 / Khana-80 splits."""
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(splits_dir, exist_ok=True)
    os.makedirs(configs_dir, exist_ok=True)

    metadata = load_dish_metadata()
    khana_30_classes = [metadata[dish_id]["khana_class"] for dish_id in sorted(metadata.keys())]
    label_map_30 = {cls_name: idx for idx, cls_name in enumerate(khana_30_classes)}
    label_map_80 = {row["khana_class"]: row["class_idx_80"] for row in audit["class_stats"]}

    records_30 = [r for r in audit["valid_records"] if r["khana_class"] in label_map_30]
    tr30, va30, te30 = build_stratified_khana_splits(records_30, ratios=ratios_30, seed=seed)
    tr80, va80, te80 = build_stratified_khana_splits(audit["valid_records"], ratios=ratios_80, seed=seed)

    _write_manifest_csv(os.path.join(splits_dir, "khana_30_train.csv"), tr30, label_map_30)
    _write_manifest_csv(os.path.join(splits_dir, "khana_30_val.csv"), va30, label_map_30)
    _write_manifest_csv(os.path.join(splits_dir, "khana_30_test.csv"), te30, label_map_30)

    _write_manifest_csv(os.path.join(splits_dir, "khana_80_train.csv"), tr80, label_map_80)
    _write_manifest_csv(os.path.join(splits_dir, "khana_80_val.csv"), va80, label_map_80)
    _write_manifest_csv(os.path.join(splits_dir, "khana_80_test.csv"), te80, label_map_80)

    summary = dict(audit["summary"])
    summary["splits"] = {
        "seed": seed,
        "khana_30_ratios": list(ratios_30),
        "khana_30_counts": {"train": len(tr30), "val": len(va30), "test": len(te30)},
        "khana_80_ratios": list(ratios_80),
        "khana_80_counts": {"train": len(tr80), "val": len(va80), "test": len(te80)},
    }

    with open(os.path.join(processed_dir, "khana_audit_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(os.path.join(processed_dir, "khana_class_counts.csv"), "w", encoding="utf-8", newline="") as f:
        fieldnames = [
            "class_idx_80", "khana_class", "in_scope_30", "dish_id",
            "valid_images", "hidden_junk_files", "corrupt_files",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(audit["class_stats"])

    classes_payload = {
        "num_classes": len(khana_30_classes),
        "classes": [
            {
                "label_idx": label_map_30[metadata[dish_id]["khana_class"]],
                "dish_id": dish_id,
                "khana_class": metadata[dish_id]["khana_class"],
                "portion_category": metadata[dish_id]["portion_category"],
            }
            for dish_id in sorted(metadata.keys())
        ],
    }
    with open(os.path.join(configs_dir, "khana_30_classes.json"), "w", encoding="utf-8") as f:
        json.dump(classes_payload, f, indent=2)

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit Khana dataset and generate stratified train/val/test CSVs.")
    parser.add_argument("--khana-dir", default=DEFAULT_KHANA_DIR, help="Path to Khana class directory root.")
    parser.add_argument("--workers", type=int, default=16, help="Worker threads for PIL verification.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified splits.")
    parser.add_argument("--skip-verify", action="store_true", help="Skip PIL image header verification.")
    args = parser.parse_args()

    audit = audit_khana_dataset(args.khana_dir, workers=args.workers, verify_images=not args.skip_verify)
    summary = save_outputs(audit, seed=args.seed)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

