"""Stratified train/val/test splitter and sacred test-set SHA-256 manifest manager."""

import argparse
import csv
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from src.utils.dataset_qa import load_annotations, sha256_file


def _allocate_counts(
    total: int,
    ratios: Tuple[float, float, float],
    deficits: Optional[List[float]] = None,
) -> Tuple[int, int, int]:
    """Allocate integer counts summing to total, balancing rounding ties using remaining deficits."""
    raw = [total * r for r in ratios]
    floored = [int(x) for x in raw]
    remainder = total - sum(floored)
    if deficits is not None:
        order = sorted(
            range(3),
            key=lambda idx: (round(raw[idx] - floored[idx], 9), deficits[idx] - floored[idx]),
            reverse=True,
        )
    else:
        order = sorted(range(3), key=lambda idx: raw[idx] - floored[idx], reverse=True)
    for idx in order[:remainder]:
        floored[idx] += 1
    if deficits is not None:
        for idx in range(3):
            deficits[idx] += raw[idx] - floored[idx]
    return floored[0], floored[1], floored[2]


def stratified_split_rows(
    rows: Sequence[Dict[str, str]],
    train_ratio: float = 250 / 450,
    val_ratio: float = 100 / 450,
    test_ratio: float = 100 / 450,
    seed: int = 42,
    stratify_keys: Tuple[str, ...] = ("dish_id", "portion_size"),
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """Split rows into stratified train, val, and test lists with deterministic shuffling."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if total_ratio <= 0:
        raise ValueError("Split ratios must sum to a positive value")
    ratios = (train_ratio / total_ratio, val_ratio / total_ratio, test_ratio / total_ratio)

    rng = random.Random(seed)
    groups: Dict[Tuple[str, ...], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = tuple(row.get(k, "") for k in stratify_keys)
        groups[key].append(dict(row))

    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []
    deficits = [0.0, 0.0, 0.0]

    # First pass handles strata large enough for multi-way split; tiny strata fall back to leftover pool
    leftover_by_dish: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for key in sorted(groups.keys()):
        bucket = list(groups[key])
        rng.shuffle(bucket)
        if len(bucket) < 3:
            leftover_by_dish[key[0] if key else ""].extend(bucket)
            continue
        n_tr, n_va, n_te = _allocate_counts(len(bucket), ratios, deficits=deficits)
        train_rows.extend(bucket[:n_tr])
        val_rows.extend(bucket[n_tr:n_tr + n_va])
        test_rows.extend(bucket[n_tr + n_va:n_tr + n_va + n_te])

    for dish_key in sorted(leftover_by_dish.keys()):
        bucket = leftover_by_dish[dish_key]
        rng.shuffle(bucket)
        n_tr, n_va, n_te = _allocate_counts(len(bucket), ratios, deficits=deficits)
        train_rows.extend(bucket[:n_tr])
        val_rows.extend(bucket[n_tr:n_tr + n_va])
        test_rows.extend(bucket[n_tr + n_va:n_tr + n_va + n_te])

    return train_rows, val_rows, test_rows


def _write_split_csv(filepath: str, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    with open(filepath, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_test_manifest(
    test_rows: Sequence[Dict[str, str]],
    images_dir: str,
    manifest_path: str,
) -> List[Tuple[str, str]]:
    """Compute SHA-256 checksums for every test image and save standard sha256sum manifest."""
    entries: List[Tuple[str, str]] = []
    for row in sorted(test_rows, key=lambda r: r["filename"]):
        rel_path = row["filename"].replace("\\", "/")
        abs_path = os.path.join(images_dir, row["filename"])
        if not os.path.isfile(abs_path):
            raise FileNotFoundError(f"Test image missing while writing manifest: {abs_path}")
        entries.append((sha256_file(abs_path), rel_path))

    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        for digest, rel_path in entries:
            f.write(f"{digest}  {rel_path}\n")
    return entries


def verify_test_manifest(manifest_path: str, images_dir: str) -> Tuple[bool, List[str]]:
    """Verify every SHA-256 entry in manifest_path matches images_dir on disk."""
    issues: List[str] = []
    if not os.path.isfile(manifest_path):
        return False, [f"Manifest file does not exist: {manifest_path}"]

    with open(manifest_path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\r\n") for line in f if line.strip() and not line.lstrip().startswith("#")]

    if not lines:
        return False, ["Manifest file contains no entries"]

    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            issues.append(f"Malformed manifest line: {line!r}")
            continue
        expected_hash, rel_path = parts
        full_path = os.path.join(images_dir, rel_path)
        if not os.path.isfile(full_path):
            issues.append(f"Missing test image: {rel_path}")
            continue
        actual_hash = sha256_file(full_path)
        if actual_hash != expected_hash:
            issues.append(f"Checksum mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}")

    return len(issues) == 0, issues


def build_and_freeze_splits(
    csv_path: str,
    images_dir: str,
    out_dir: str,
    train_ratio: float = 250 / 450,
    val_ratio: float = 100 / 450,
    test_ratio: float = 100 / 450,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate stratified CSV splits and freeze test_set_manifest.sha256."""
    rows, errors = load_annotations(csv_path)
    if errors:
        raise ValueError(f"Cannot split invalid annotations CSV: {errors}")
    if not rows:
        raise ValueError("Cannot split empty annotations CSV")

    fieldnames = [k for k in rows[0].keys() if k != "_row_num"]
    train_rows, val_rows, test_rows = stratified_split_rows(
        rows, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )

    _write_split_csv(os.path.join(out_dir, "weighed_train.csv"), train_rows, fieldnames)
    _write_split_csv(os.path.join(out_dir, "weighed_val.csv"), val_rows, fieldnames)
    _write_split_csv(os.path.join(out_dir, "weighed_test.csv"), test_rows, fieldnames)
    write_test_manifest(test_rows, images_dir, os.path.join(out_dir, "test_set_manifest.sha256"))

    return {"train": len(train_rows), "val": len(val_rows), "test": len(test_rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stratified splitter and SHA-256 manifest tool for Stage 2.")
    parser.add_argument("--csv", help="Master annotations CSV path.")
    parser.add_argument("--images-dir", required=True, help="Directory containing weighed images.")
    parser.add_argument("--out-dir", default="data/splits", help="Output split directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--verify", default=None, help="Verify existing test_set_manifest.sha256 path.")
    args = parser.parse_args()

    if args.verify:
        ok, issues = verify_test_manifest(args.verify, args.images_dir)
        if ok:
            print(f"OK: Test manifest verified cleanly: {args.verify}")
            return 0
        print(f"FAILED: {len(issues)} issue(s) in {args.verify}")
        for issue in issues:
            print(f"  - {issue}")
        return 1

    if not args.csv:
        parser.error("--csv is required unless --verify is provided")

    counts = build_and_freeze_splits(args.csv, args.images_dir, args.out_dir, seed=args.seed)
    print(f"Generated splits in {args.out_dir}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
