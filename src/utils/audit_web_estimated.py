"""Audit the exploratory Tarla Dalal web_estimated collection without treating estimates as ground truth."""

import argparse
import csv
import json
import os
from collections import Counter
from typing import Any, Dict, List

from PIL import Image

from src.utils.dataset_qa import compute_blur_score, compute_dhash, hamming_distance, sha256_file
from src.utils.dish_registry import load_dish_metadata

EXACT_TITLE_ALIASES = {
    "chapati": "chapati",
    "roti": "chapati",
    "phulka": "chapati",
    "aloo paratha": "aloo_paratha",
    "aloo paratha1": "aloo_paratha",
    "calorie stuffed aloo paratha": "aloo_paratha",
    "dal khichdi": "dal_khichdi",
    "vada pav": "vada_pav",
    "chole bhature": "chole_bhature",
    "medu vada": "medu_vada",
    "pav bhaji": "pav_bhaji",
    "kanda poha": "poha",
    "poha": "poha",
    "aloo gobi": "aloo_gobi",
    "aloo gobhi": "aloo_gobi",
    "aloo mutter": "aloo_mutter",
    "aloo matar": "aloo_mutter",
    "palak paneer": "palak_paneer",
    "paneer masala": "paneer_masala",
    "chana masala": "chana_masala",
    "chole": "chana_masala",
    "bhindi masala": "bhindi_masala",
    "anda curry": "anda_curry",
    "egg curry": "anda_curry",
    "fish curry": "fish_curry",
    "rajma chawal": "rajma_chawal",
    "biryani": "biryani",
    "navratan korma": "navratan_korma",
    "puri bhaji": "puri_bhaji",
    "garlic naan": "garlic_naan",
    "amritsari kulcha": "amritsari_kulcha",
    "masala dosa": "masala_dosa",
    "idli": "idli",
    "uttapam": "uttapam",
    "samosa": "samosa",
    "gujarati samosa": "samosa",
    "dhokla": "dhokla",
    "onion pakoda": "onion_pakoda",
    "seekh kebab": "seekh_kebab",
    "hara bhara kabab": "hara_bhara_kabab",
}


def audit_web_estimated(
    base_dir: str = os.path.join("data", "raw", "weighed_photos", "web_estimated"),
    min_blur_var: float = 50.0,
    max_dup_hamming: int = 4,
) -> Dict[str, Any]:
    """Inspect image integrity, blur, duplicates, weight status, and 30-dish scope overlap."""
    csv_path = os.path.join(base_dir, "annotations.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing annotations CSV: {csv_path}")

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    metadata = load_dish_metadata()
    exact_matches: Counter = Counter()
    substring_matches: Counter = Counter()
    weight_statuses: Counter = Counter()
    weight_buckets: Counter = Counter()

    missing_files: List[str] = []
    corrupt_files: List[Dict[str, str]] = []
    blurry_files: List[Dict[str, Any]] = []
    formats: Counter = Counter()
    sha_groups: Dict[str, List[str]] = {}
    dhashes: List[tuple] = []

    for row in rows:
        weight_statuses[row.get("weight_status", "")] += 1
        weight_buckets[row.get("estimated_weight_g", "")] += 1
        title = row.get("recipe_title", "").strip().lower()
        if title in EXACT_TITLE_ALIASES:
            exact_matches[EXACT_TITLE_ALIASES[title]] += 1
        for dish_id, info in metadata.items():
            if info["khana_class"] in title:
                substring_matches[dish_id] += 1

        rel = row.get("filename", "")
        full_path = os.path.join(base_dir, rel)
        if not os.path.isfile(full_path):
            missing_files.append(rel)
            continue
        try:
            with Image.open(full_path) as img:
                formats[img.format or "UNKNOWN"] += 1
                blur_score = compute_blur_score(img)
                dhash_val = compute_dhash(img)
                if blur_score < min_blur_var:
                    blurry_files.append({"filename": rel, "laplacian_var": round(blur_score, 2)})
                dhashes.append((rel, dhash_val))
            sha = sha256_file(full_path)
            sha_groups.setdefault(sha, []).append(rel)
        except Exception as exc:
            corrupt_files.append({"filename": rel, "error": str(exc)})

    exact_dups = [files for files in sha_groups.values() if len(files) > 1]
    near_dups = [
        {"file_a": dhashes[i][0], "file_b": dhashes[j][0], "hamming_distance": dist}
        for i in range(len(dhashes))
        for j in range(i + 1, len(dhashes))
        if (dist := hamming_distance(dhashes[i][1], dhashes[j][1])) <= max_dup_hamming
    ]

    return {
        "base_dir": base_dir.replace("\\", "/"),
        "total_rows": len(rows),
        "weight_status_counts": dict(weight_statuses),
        "estimated_weight_g_buckets": dict(weight_buckets),
        "is_scale_weighed_ground_truth": False,
        "exact_scope_matches_count": sum(exact_matches.values()),
        "exact_scope_dishes_covered": len(exact_matches),
        "exact_scope_dish_counts": dict(sorted(exact_matches.items())),
        "substring_scope_matches_count": sum(substring_matches.values()),
        "substring_scope_dishes_covered": len(substring_matches),
        "missing_files": missing_files,
        "corrupt_files": corrupt_files,
        "formats": dict(formats),
        "blurry_count": len(blurry_files),
        "blurry_files": blurry_files,
        "exact_duplicate_groups": exact_dups,
        "near_duplicate_pairs": near_dups,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit exploratory web_estimated photos.")
    parser.add_argument("--dir", default=os.path.join("data", "raw", "weighed_photos", "web_estimated"))
    parser.add_argument("--out-json", default=os.path.join("data", "processed", "web_estimated_audit.json"))
    args = parser.parse_args()

    summary = audit_web_estimated(args.dir)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
