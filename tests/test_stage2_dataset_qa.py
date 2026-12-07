"""Unit tests for Stage 2 dataset QA, blur/duplicate checks, stratified splitting, and SHA-256 manifest."""

import csv
import os
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageFilter

from src.utils.dataset_qa import (
    REQUIRED_COLUMNS,
    compute_blur_score,
    compute_dhash,
    hamming_distance,
    validate_annotations_and_images,
)
from src.utils.split_weighed_photos import build_and_freeze_splits, verify_test_manifest


def _make_textured_image(path: str, seed: int = 0, blur: bool = False) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    img.save(path, format="JPEG", quality=95)


class Stage2DatasetQATests(unittest.TestCase):
    def test_blur_score_distinguishes_sharp_from_blurred(self):
        with tempfile.TemporaryDirectory() as tmp:
            sharp_path = os.path.join(tmp, "sharp.jpg")
            blur_path = os.path.join(tmp, "blur.jpg")
            _make_textured_image(sharp_path, seed=1, blur=False)
            _make_textured_image(blur_path, seed=1, blur=True)
            with Image.open(sharp_path) as s_im, Image.open(blur_path) as b_im:
                self.assertGreater(compute_blur_score(s_im), compute_blur_score(b_im) * 10.0)

    def test_dhash_catches_near_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "a.jpg")
            p2 = os.path.join(tmp, "b.jpg")
            _make_textured_image(p1, seed=7)
            with Image.open(p1) as im:
                im.resize((120, 120)).save(p2, format="JPEG", quality=90)
            with Image.open(p1) as i1, Image.open(p2) as i2:
                self.assertLessEqual(hamming_distance(compute_dhash(i1), compute_dhash(i2)), 4)

    def test_qa_and_stratified_split_and_sha256_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "images")
            split_dir = os.path.join(tmp, "splits")
            os.makedirs(img_dir)

            csv_path = os.path.join(tmp, "annotations.csv")
            dishes = ["palak_paneer", "biryani", "idli"]
            portions = ["small", "medium", "large"]
            rows = []
            seq = 1
            for dish in dishes:
                for portion in portions:
                    for rep in range(3):
                        fname = f"{dish}_{portion}_top_{seq:03d}.jpg"
                        _make_textured_image(os.path.join(img_dir, fname), seed=seq * 13)
                        rows.append({
                            "image_id": f"{dish}_{portion}_top_{seq:03d}",
                            "filename": fname,
                            "dish_id": dish,
                            "true_cooked_grams": str(100 + seq * 5),
                            "portion_size": portion,
                            "plate_type": "medium_plate",
                            "lighting": "indoor_natural" if rep % 2 == 0 else "indoor_artificial",
                            "angle": "top" if rep % 2 == 0 else "45deg",
                            "reference_object_present": "true",
                            "raw_weighed": "false",
                            "raw_total_grams": "",
                            "collector": "A",
                            "timestamp": "2026-12-06T00:00:00",
                            "notes": "",
                        })
                        seq += 1

            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=REQUIRED_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)

            report = validate_annotations_and_images(csv_path, img_dir, min_per_dish=9)
            self.assertTrue(report["passed_metadata_and_integrity"], report["errors"])
            self.assertEqual(report["total_rows"], 27)
            self.assertEqual(report["exact_duplicates"], [])

            counts = build_and_freeze_splits(csv_path, img_dir, split_dir, seed=42)
            self.assertEqual(sum(counts.values()), 27)
            self.assertGreater(counts["test"], 0)

            manifest_path = os.path.join(split_dir, "test_set_manifest.sha256")
            ok, issues = verify_test_manifest(manifest_path, img_dir)
            self.assertTrue(ok, issues)

            # Tampering with a test image must fail verification
            with open(os.path.join(split_dir, "weighed_test.csv"), "r", encoding="utf-8") as f:
                test_rows = list(csv.DictReader(f))
            tampered_file = os.path.join(img_dir, test_rows[0]["filename"])
            _make_textured_image(tampered_file, seed=9999)
            ok_after, issues_after = verify_test_manifest(manifest_path, img_dir)
            self.assertFalse(ok_after)
            self.assertTrue(any("Checksum mismatch" in msg for msg in issues_after))


if __name__ == "__main__":
    unittest.main(verbosity=2)

