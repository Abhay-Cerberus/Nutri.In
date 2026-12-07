"""Automated QA pipeline for Stage 2 weighed food photographs and annotation CSVs."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import laplace

from src.utils.dish_registry import get_frozen_dish_ids

REQUIRED_COLUMNS = [
    "image_id",
    "filename",
    "dish_id",
    "true_cooked_grams",
    "portion_size",
    "plate_type",
    "lighting",
    "angle",
    "reference_object_present",
    "raw_weighed",
    "raw_total_grams",
    "collector",
    "timestamp",
    "notes",
]

VALID_PORTION_SIZES = {"small", "medium", "large"}
VALID_ANGLES = {"top", "45deg", "side"}
VALID_LIGHTING = {"indoor_natural", "indoor_artificial", "outdoor", "flash"}
VALID_BOOL = {"true", "false"}


def sha256_file(filepath: str, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(filepath, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = ImageOps.exif_transpose(image).convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two integer bit-hashes."""
    return (hash_a ^ hash_b).bit_count()


def compute_blur_score(image: Image.Image, max_dim: int = 512) -> float:
    """Compute variance of the Laplacian on a grayscale copy normalized to max_dim."""
    gray = ImageOps.exif_transpose(image).convert("L")
    w, h = gray.size
    if max(w, h) > max_dim and max(w, h) > 0:
        scale = max_dim / float(max(w, h))
        gray = gray.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    lap = laplace(arr)
    return float(np.var(lap))


def load_annotations(csv_path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    """Load annotation CSV rows, skipping '#' comment lines, returning (rows, errors)."""
    errors: List[str] = []
    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        filtered = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(filtered)
        if not reader.fieldnames:
            return [], ["Annotation CSV has no header row"]
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing_cols:
            errors.append(f"Missing required CSV columns: {missing_cols}")
        for idx, row in enumerate(reader, start=1):
            cleaned = {k: (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k is not None}
            cleaned["_row_num"] = str(idx)
            rows.append(cleaned)
    return rows, errors


def validate_annotations_and_images(
    csv_path: str,
    images_dir: str,
    min_blur_var: float = 50.0,
    max_duplicate_hamming: int = 4,
    min_per_dish: int = 12,
    valid_dish_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run metadata, image-integrity, blur, duplicate, and coverage QA checks."""
    rows, errors = load_annotations(csv_path)
    frozen_dishes = set(valid_dish_ids or get_frozen_dish_ids())
    warnings: List[str] = []

    seen_ids: set = set()
    seen_filenames: set = set()
    sha_to_files: Dict[str, List[str]] = defaultdict(list)
    dhashes: List[Tuple[str, int]] = []
    blurry_images: List[Dict[str, Any]] = []

    dish_counts: Counter = Counter()
    portion_by_dish: Dict[str, Counter] = defaultdict(Counter)
    lighting_by_dish: Dict[str, set] = defaultdict(set)
    angle_by_dish: Dict[str, set] = defaultdict(set)

    for row in rows:
        row_tag = f"row {row.get('_row_num', '?')}"
        image_id = row.get("image_id", "")
        filename = row.get("filename", "")
        dish_id = row.get("dish_id", "")

        if not image_id:
            errors.append(f"{row_tag}: missing image_id")
        elif image_id in seen_ids:
            errors.append(f"{row_tag}: duplicate image_id {image_id!r}")
        seen_ids.add(image_id)

        if not filename:
            errors.append(f"{row_tag}: missing filename")
        elif filename in seen_filenames:
            errors.append(f"{row_tag}: duplicate filename {filename!r}")
        seen_filenames.add(filename)

        if dish_id not in frozen_dishes:
            errors.append(f"{row_tag}: invalid dish_id {dish_id!r} (not in frozen 30 dishes)")
        else:
            dish_counts[dish_id] += 1

        grams_txt = row.get("true_cooked_grams", "")
        try:
            grams = float(grams_txt)
            if not math.isfinite(grams) or grams <= 0:
                errors.append(f"{row_tag}: true_cooked_grams must be > 0, got {grams_txt!r}")
        except ValueError:
            errors.append(f"{row_tag}: invalid true_cooked_grams {grams_txt!r}")

        portion = row.get("portion_size", "").lower()
        if portion not in VALID_PORTION_SIZES:
            errors.append(f"{row_tag}: invalid portion_size {portion!r}")
        elif dish_id in frozen_dishes:
            portion_by_dish[dish_id][portion] += 1

        angle = row.get("angle", "").lower()
        if angle not in VALID_ANGLES:
            errors.append(f"{row_tag}: invalid angle {angle!r}")
        elif dish_id in frozen_dishes:
            angle_by_dish[dish_id].add(angle)

        lighting = row.get("lighting", "").lower()
        if lighting not in VALID_LIGHTING:
            errors.append(f"{row_tag}: invalid lighting {lighting!r}")
        elif dish_id in frozen_dishes:
            lighting_by_dish[dish_id].add(lighting)

        ref_present = row.get("reference_object_present", "").lower()
        if ref_present not in VALID_BOOL:
            errors.append(f"{row_tag}: reference_object_present must be true/false, got {ref_present!r}")
        elif ref_present == "false":
            warnings.append(f"{row_tag} ({filename}): reference_object_present=false (no ₹5 coin)")

        raw_weighed = row.get("raw_weighed", "").lower()
        if raw_weighed not in VALID_BOOL:
            errors.append(f"{row_tag}: raw_weighed must be true/false, got {raw_weighed!r}")
        elif raw_weighed == "true":
            raw_txt = row.get("raw_total_grams", "")
            try:
                raw_g = float(raw_txt)
                if not math.isfinite(raw_g) or raw_g <= 0:
                    errors.append(f"{row_tag}: raw_total_grams must be > 0 when raw_weighed=true")
            except ValueError:
                errors.append(f"{row_tag}: raw_total_grams missing/invalid when raw_weighed=true")

        if filename:
            full_path = os.path.join(images_dir, filename)
            if not os.path.isfile(full_path):
                errors.append(f"{row_tag}: image file missing on disk: {full_path}")
                continue
            try:
                with Image.open(full_path) as img:
                    img.verify()
                with Image.open(full_path) as img:
                    blur_var = compute_blur_score(img)
                    dhash_val = compute_dhash(img)
            except Exception as exc:
                errors.append(f"{row_tag}: unreadable/corrupt image {filename}: {exc}")
                continue

            sha = sha256_file(full_path)
            sha_to_files[sha].append(filename)
            dhashes.append((filename, dhash_val))
            if blur_var < min_blur_var:
                blurry_images.append({"filename": filename, "laplacian_var": round(blur_var, 2)})
                warnings.append(f"Blurry image {filename}: Laplacian var {blur_var:.2f} < {min_blur_var}")

    exact_duplicates = [files for files in sha_to_files.values() if len(files) > 1]
    for group in exact_duplicates:
        errors.append(f"Exact duplicate image bytes detected: {group}")

    near_duplicates: List[Dict[str, Any]] = []
    for i in range(len(dhashes)):
        file_a, hash_a = dhashes[i]
        for j in range(i + 1, len(dhashes)):
            file_b, hash_b = dhashes[j]
            dist = hamming_distance(hash_a, hash_b)
            if dist <= max_duplicate_hamming:
                near_duplicates.append({"file_a": file_a, "file_b": file_b, "hamming_distance": dist})
                warnings.append(f"Near-duplicate images ({dist} bits): {file_a} <-> {file_b}")

    under_covered_dishes = []
    for dish_id in sorted(frozen_dishes):
        count = dish_counts[dish_id]
        if count < min_per_dish:
            under_covered_dishes.append({"dish_id": dish_id, "count": count, "target_min": min_per_dish})
        if count > 0 and len(lighting_by_dish[dish_id]) < 2:
            warnings.append(f"{dish_id}: only {len(lighting_by_dish[dish_id])} lighting condition(s) recorded")
        if count > 0 and len(angle_by_dish[dish_id]) < 2:
            warnings.append(f"{dish_id}: only {len(angle_by_dish[dish_id])} camera angle(s) recorded")

    return {
        "total_rows": len(rows),
        "valid_dish_count": len([d for d in frozen_dishes if dish_counts[d] > 0]),
        "errors": errors,
        "warnings": warnings,
        "blurry_images": blurry_images,
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
        "under_covered_dishes": under_covered_dishes,
        "dish_counts": dict(sorted(dish_counts.items())),
        "passed_metadata_and_integrity": len(errors) == 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 2 weighed photo dataset.")
    parser.add_argument("--csv", required=True, help="Path to annotations CSV.")
    parser.add_argument("--images-dir", required=True, help="Directory containing weighed photos.")
    parser.add_argument("--min-blur-var", type=float, default=50.0, help="Laplacian variance blur threshold.")
    parser.add_argument("--max-dup-hamming", type=int, default=4, help="Max dHash Hamming distance for near-dups.")
    parser.add_argument("--min-per-dish", type=int, default=12, help="Minimum images per frozen dish.")
    parser.add_argument("--report-out", default=None, help="Optional JSON path to write QA report.")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any error or under-coverage occurs.")
    args = parser.parse_args()

    report = validate_annotations_and_images(
        csv_path=args.csv,
        images_dir=args.images_dir,
        min_blur_var=args.min_blur_var,
        max_duplicate_hamming=args.max_dup_hamming,
        min_per_dish=args.min_per_dish,
    )
    if args.report_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    print(f"Total rows: {report['total_rows']} | Dishes represented: {report['valid_dish_count']}/30")
    print(f"Errors: {len(report['errors'])} | Warnings: {len(report['warnings'])}")
    print(f"Blurry: {len(report['blurry_images'])} | Exact dups: {len(report['exact_duplicates'])} | Near dups: {len(report['near_duplicates'])}")
    for err in report["errors"][:20]:
        print(f"  [ERROR] {err}")
    for warn in report["warnings"][:20]:
        print(f"  [WARN]  {warn}")

    if args.strict and (report["errors"] or report["under_covered_dishes"]):
        return 1
    return 0 if not report["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

