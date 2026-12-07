"""Unit tests for Stage 2 web_estimated audit, Stage 4 segmentation/ablation, Stage 5 refiner/plots, Stage 6 frontend/runner."""

import csv
import json
import os
import tempfile
import unittest

import numpy as np
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from run_benchmark import run_benchmark_suite
from src.app.backend.main import app
from src.benchmark.plots import (
    plot_error_boxplot,
    plot_error_vs_portion_size,
    save_qualitative_panel,
)
from src.benchmark.run_refiner_experiment import format_refiner_markdown, run_refiner_ablation
from src.models.evaluate_classifier import (
    compute_classification_report_metrics,
    format_stage3_markdown,
    save_confusion_matrix_figure,
)
from src.models.run_stage4_ablation import run_stage4_ablation
from src.models.train_portion_regressor import WeighedPortionDataset
from src.segmentation.segmenter import (
    benchmark_grabcut_on_masks,
    compute_binary_dice,
    compute_binary_iou,
    evaluate_mask_predictions,
)
from src.utils.audit_web_estimated import audit_web_estimated


class Stage456ExtensionTests(unittest.TestCase):
    def test_audit_web_estimated_on_synthetic_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = os.path.join(tmp, "images")
            os.makedirs(img_dir)

            a_arr = np.full((80, 80, 3), 240, dtype=np.uint8)
            a_arr[15:65, 15:65] = [50, 140, 60]
            Image.fromarray(a_arr).save(os.path.join(img_dir, "a.png"))
            # Exact binary copy of a.png to test SHA duplicate detection
            with open(os.path.join(img_dir, "a.png"), "rb") as src, open(os.path.join(img_dir, "a_dup.png"), "wb") as dst:
                dst.write(src.read())

            csv_path = os.path.join(tmp, "annotations.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["filename", "recipe_title", "weight_status", "estimated_weight_g"]
                )
                writer.writeheader()
                writer.writerows([
                    {"filename": "images/a.png", "recipe_title": "Palak Paneer", "weight_status": "estimated_not_measured", "estimated_weight_g": "200"},
                    {"filename": "images/a_dup.png", "recipe_title": "Aloo Bhujia", "weight_status": "estimated_not_measured", "estimated_weight_g": "80"},
                    {"filename": "images/missing.png", "recipe_title": "Chapati", "weight_status": "estimated_not_measured", "estimated_weight_g": "60"},
                ])

            res = audit_web_estimated(tmp)
            self.assertEqual(res["total_rows"], 3)
            self.assertFalse(res["is_scale_weighed_ground_truth"])
            self.assertEqual(res["exact_scope_matches_count"], 2)
            self.assertEqual(res["exact_scope_dishes_covered"], 2)
            self.assertEqual(res["missing_files"], ["images/missing.png"])
            self.assertEqual(len(res["exact_duplicate_groups"]), 1)

    def test_real_web_estimated_csv_marked_not_measured(self):
        real_csv = os.path.join("data", "raw", "weighed_photos", "web_estimated", "annotations.csv")
        if not os.path.isfile(real_csv):
            self.skipTest("Optional local web_estimated dataset not present.")
        with open(real_csv, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertGreaterEqual(len(rows), 400)
        statuses = {r.get("weight_status") for r in rows}
        self.assertEqual(statuses, {"estimated_not_measured"})

    def test_segmentation_metrics_and_grabcut_benchmark(self):
        a = np.zeros((10, 10), dtype=np.uint8)
        b = np.zeros((10, 10), dtype=np.uint8)
        a[2:6, 2:6] = 1
        b[2:6, 4:8] = 1

        self.assertAlmostEqual(compute_binary_iou(a, a), 1.0)
        self.assertAlmostEqual(compute_binary_dice(a, a), 1.0)
        self.assertAlmostEqual(compute_binary_iou(a, b), 8.0 / 24.0, places=4)
        self.assertAlmostEqual(compute_binary_dice(a, b), 16.0 / 32.0, places=4)

        summary = evaluate_mask_predictions([a, a], [a, b])
        self.assertEqual(summary["n"], 2)
        self.assertGreater(summary["mean_iou"], 0.6)

        with self.assertRaises(ValueError):
            evaluate_mask_predictions([], [])

        with tempfile.TemporaryDirectory() as tmp:
            imgs = os.path.join(tmp, "imgs")
            masks = os.path.join(tmp, "masks")
            os.makedirs(imgs)
            os.makedirs(masks)

            plate = np.full((96, 96, 3), 240, dtype=np.uint8)
            plate[24:72, 24:72] = [170, 80, 40]
            Image.fromarray(plate).save(os.path.join(imgs, "sample.jpg"))

            gt = np.zeros((96, 96), dtype=np.uint8)
            gt[24:72, 24:72] = 255
            Image.fromarray(gt).save(os.path.join(masks, "sample.png"))

            manifest = os.path.join(tmp, "val.csv")
            with open(manifest, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_id", "dish_id", "filename"])
                w.writeheader()
                w.writerow({"image_id": "1", "dish_id": "paneer_masala", "filename": "sample.jpg"})

            gc_metrics = benchmark_grabcut_on_masks(manifest, imgs, masks, image_size=96)
            self.assertEqual(gc_metrics["n"], 1)
            self.assertGreater(gc_metrics["mean_iou"], 0.2)

    def test_weighed_portion_dataset_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "p1.png")
            Image.new("RGB", (64, 64), (100, 120, 80)).save(img_path)
            manifest = os.path.join(tmp, "train.csv")
            with open(manifest, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_id", "dish_id", "filename", "true_cooked_grams"])
                w.writeheader()
                w.writerow({"image_id": "img1", "dish_id": "palak_paneer", "filename": "p1.png", "true_cooked_grams": "210"})

            ds = WeighedPortionDataset(manifest, tmp, lambda im: im.size, {"palak_paneer": 0})
            self.assertEqual(len(ds), 1)
            out_tf, d_idx, grams, img_id, d_id = ds[0]
            self.assertEqual(out_tf, (64, 64))
            self.assertEqual(d_idx, 0)
            self.assertEqual(grams, 210.0)
            self.assertEqual(img_id, "img1")
            self.assertEqual(d_id, "palak_paneer")

    def test_stage4_ablation_outputs_table_failures_and_plots(self):
        records = [
            {"image_id": "1", "dish_id": "biryani", "portion_size": "large", "true_grams": 280.0, "prior_g": 225.0, "geometry_g": 270.0, "regression_g": 278.0},
            {"image_id": "2", "dish_id": "chapati", "portion_size": "small", "true_grams": 55.0, "prior_g": 70.0, "geometry_g": 58.0, "regression_g": 56.0},
            {"image_id": "3", "dish_id": "palak_paneer", "portion_size": "medium", "true_grams": 200.0, "prior_g": 180.0, "geometry_g": 195.0, "regression_g": 199.0},
            {"image_id": "4", "dish_id": "idli", "portion_size": "medium", "true_grams": 140.0, "prior_g": 120.0, "geometry_g": 135.0, "regression_g": 139.0},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            res = run_stage4_ablation(records, out_dir=tmp, figures_dir=tmp, save_plots=True)
            self.assertEqual(len(res["ablation"]), 4)
            self.assertTrue(os.path.isfile(res["ablation_md"]))
            self.assertTrue(os.path.isfile(res["failures_csv"]))
            self.assertTrue(os.path.isfile(res["plots"]["scatter"]))
            self.assertTrue(os.path.isfile(res["plots"]["bland_altman"]))
            self.assertGreater(os.path.getsize(res["plots"]["scatter"]), 0)

    def test_refiner_experiment_limits_worst_case_error(self):
        with self.assertRaises(ValueError):
            run_refiner_ablation(cases=None, use_synthetic_defaults=False)

        summary = run_refiner_ablation(use_synthetic_defaults=True)
        self.assertGreater(summary["clamped_cases"], 0)
        unc = summary["variants"]["unconstrained_refiner"]
        con = summary["variants"]["constrained_refiner"]
        self.assertLessEqual(con["calorie_mae_kcal"], unc["calorie_mae_kcal"])
        self.assertLessEqual(con["max_kcal_error"], unc["max_kcal_error"])
        md = format_refiner_markdown(summary)
        self.assertIn("Constrained refiner ([0.70, 1.30])", md)

    def test_stage5_plots_render_valid_png_files(self):
        sys_recs = {
            "Nutri.In": [
                {"true_kcal": 250.0, "pred_kcal": 265.0, "true_grams": 150.0, "pred_grams": 159.0, "portion_size": "small"},
                {"true_kcal": 500.0, "pred_kcal": 470.0, "true_grams": 300.0, "pred_grams": 282.0, "portion_size": "large"},
            ],
            "GPT-4o": [
                {"true_kcal": 250.0, "pred_kcal": 340.0, "true_grams": 150.0, "pred_grams": 200.0, "portion_size": "small"},
                {"true_kcal": 500.0, "pred_kcal": 380.0, "true_grams": 300.0, "pred_grams": 220.0, "portion_size": "large"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p1 = plot_error_boxplot(sys_recs, os.path.join(tmp, "box.png"))
            p2 = plot_error_vs_portion_size(sys_recs, os.path.join(tmp, "bars.png"))

            img_p = os.path.join(tmp, "dish.png")
            Image.new("RGB", (64, 64), (200, 110, 50)).save(img_p)
            p3 = save_qualitative_panel(
                [{"image_path": img_p, "dish_id": "biryani", "true_grams": 250, "true_kcal": 420, "predictions": {"Nutri.In": "405 kcal"}}],
                os.path.join(tmp, "panel.png"),
            )
            for p in (p1, p2, p3):
                self.assertTrue(os.path.isfile(p))
                self.assertGreater(os.path.getsize(p), 500)

    def test_run_benchmark_suite_handles_present_and_missing_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc_dir = os.path.join(tmp, "processed")
            fig_dir = os.path.join(tmp, "figures")
            res_dir = os.path.join(tmp, "results")

            # Pending Stage 4 & Stage 5 case
            pending = run_benchmark_suite(
                run_stage1=True,
                run_refiner=True,
                run_stage4=True,
                run_stage5=True,
                run_web_audit=False,
                stage4_csv=os.path.join(tmp, "missing_stage4.csv"),
                results_dir=res_dir,
                processed_dir=proc_dir,
                figures_dir=fig_dir,
            )
            self.assertEqual(pending["stage1_sanity_check"]["status"], "completed")
            self.assertEqual(pending["stage5_refiner_ablation"]["status"], "completed_synthetic_stress")
            self.assertEqual(pending["stage4_ablation"]["status"], "pending")
            self.assertEqual(pending["stage5_benchmark_comparison"]["status"], "pending")

            # Populated Stage 4 CSV + Stage 5 JSONL case
            stage4_csv = os.path.join(tmp, "stage4.csv")
            with open(stage4_csv, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["image_id", "dish_id", "portion_size", "true_grams", "prior_g", "geometry_g", "regression_g"])
                w.writeheader()
                w.writerow({"image_id": "1", "dish_id": "palak_paneer", "portion_size": "medium", "true_grams": "200", "prior_g": "180", "geometry_g": "198", "regression_g": "201"})
                w.writerow({"image_id": "2", "dish_id": "idli", "portion_size": "small", "true_grams": "100", "prior_g": "120", "geometry_g": "105", "regression_g": "99"})

            os.makedirs(res_dir)
            with open(os.path.join(res_dir, "nutri_in.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"image_id": "1", "true_kcal": 300, "pred_kcal": 290, "true_grams": 200, "pred_grams": 195, "portion_size": "medium"}) + "\n")

            done = run_benchmark_suite(
                run_stage1=False,
                run_refiner=False,
                run_stage4=True,
                run_stage5=True,
                run_web_audit=False,
                stage4_csv=stage4_csv,
                results_dir=res_dir,
                processed_dir=proc_dir,
                figures_dir=fig_dir,
            )
            self.assertEqual(done["stage4_ablation"]["status"], "completed")
            self.assertEqual(done["stage5_benchmark_comparison"]["status"], "completed")
            self.assertTrue(os.path.isfile(os.path.join(proc_dir, "benchmark_comparison_table.md")))

    def test_cors_and_frontend_assets_present(self):
        middleware_classes = [m.cls for m in app.user_middleware]
        self.assertIn(CORSMiddleware, middleware_classes)

        frontend_dir = os.path.join("src", "app", "frontend")
        required = [
            "package.json",
            "vite.config.js",
            "index.html",
            os.path.join("src", "main.jsx"),
            os.path.join("src", "App.jsx"),
            os.path.join("src", "api.js"),
            os.path.join("src", "formatters.js"),
            os.path.join("src", "styles.css"),
        ]
        for rel in required:
            self.assertTrue(os.path.isfile(os.path.join(frontend_dir, rel)), f"Missing frontend file: {rel}")
        dist_dir = os.path.join(frontend_dir, "dist")
        if os.path.isdir(dist_dir):
            self.assertTrue(os.path.isfile(os.path.join(dist_dir, "index.html")))

    def test_stage3_evaluation_report_and_confusion_matrix_png(self):
        report = compute_classification_report_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["dal_khichdi", "idli"])
        self.assertAlmostEqual(report["overall_top1"], 0.75)
        self.assertEqual(len(report["flagged_below_70pct"]), 1)
        self.assertEqual(report["flagged_below_70pct"][0]["class_name"], "dal_khichdi")

        summary = {
            "model_name": "mobilenetv3_large_100",
            "checkpoint": "weights/demo.pt",
            "khana_test": {**report, "top3": 1.0, "top5": 1.0, "samples": 4},
            "latency_cpu": {"mean_ms": 10.0, "p50_ms": 9.8, "p95_ms": 12.0},
            "latency_gpu": {"mean_ms": 5.0, "p50_ms": 4.9, "p95_ms": 6.1},
        }
        md = format_stage3_markdown(summary)
        self.assertIn("Top-1 = **75.00%**", md)

        with tempfile.TemporaryDirectory() as tmp:
            cm_path = os.path.join(tmp, "cm.png")
            save_confusion_matrix_figure(report["confusion_matrix"], ["dal_khichdi", "idli"], cm_path, "Test CM")
            self.assertTrue(os.path.isfile(cm_path))
            self.assertGreater(os.path.getsize(cm_path), 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
