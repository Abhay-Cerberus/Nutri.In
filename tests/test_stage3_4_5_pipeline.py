"""Unit tests for Stage 3-6 deterministic modules: registry, top-k, geometry, fusion, metrics, parsers, refiner, API."""

import os
import tempfile
import unittest

import numpy as np
from fastapi import HTTPException
from PIL import Image

from src.app.backend.main import (
    EstimateRequest,
    RefineRequest,
    app,
    estimate_from_dish,
    health,
    list_dishes,
    refine_estimate,
    run_plate_prediction,
)
from src.benchmark.metrics import breakdown_by_portion_size, compute_benchmark_metrics
from src.benchmark.parsers import get_prompt, parse_llm_nutrition_response
from src.benchmark.refiner import apply_constrained_refinement, clamp_adjustment_factor
from src.models.dataset import compute_capped_class_weights, load_rgb_image
from src.models.portion_fusion import (
    compute_bland_altman_stats,
    compute_category_uncertainty_pct,
    generate_simplex_grid,
    grid_search_fusion_weights,
)
from src.models.portion_prior import evaluate_prior_baseline, predict_prior_only
from src.models.predictor import format_topk_predictions
from src.segmentation.geometry import (
    estimate_grams_from_geometry,
    estimate_px_per_mm_from_coin,
    fit_ellipse_tilt_factor,
    grabcut_segment_food,
)
from src.utils.dish_registry import get_frozen_dish_ids, khana_to_dish_id_map, load_dish_metadata


class Stage3To6PipelineTests(unittest.TestCase):
    def test_dish_registry_matches_30_frozen_dishes(self):
        dish_ids = get_frozen_dish_ids()
        self.assertEqual(len(dish_ids), 30)
        self.assertEqual(len(khana_to_dish_id_map()), 30)

    def test_load_rgb_image_handles_extensionless_and_palette_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "no_ext_palette")
            pal = Image.new("P", (32, 32))
            pal.save(p, format="PNG")
            rgb = load_rgb_image(p)
            self.assertEqual(rgb.mode, "RGB")
            self.assertEqual(rgb.size, (32, 32))

    def test_class_weights_and_topk_confidence_flag(self):
        weights = compute_capped_class_weights([0] * 100 + [1] * 5, num_classes=2, max_weight=5.0)
        self.assertLessEqual(max(weights), 5.0)

        classes = [{"dish_id": f"dish_{i}"} for i in range(4)]
        low_conf = format_topk_predictions([0.55, 0.25, 0.15, 0.05], classes, top_k=3, confidence_threshold=0.70)
        self.assertTrue(low_conf["needs_user_confirmation"])
        self.assertEqual(len(low_conf["top_k"]), 3)
        self.assertEqual(low_conf["top1_dish_id"], "dish_0")

        high_conf = format_topk_predictions([0.85, 0.05, 0.05, 0.05], classes, top_k=3, confidence_threshold=0.70)
        self.assertFalse(high_conf["needs_user_confirmation"])

    def test_prior_and_geometry_layers(self):
        prior = predict_prior_only("palak_paneer")
        self.assertGreater(prior["predicted_grams"], 0)
        eval_rows = evaluate_prior_baseline([
            {"image_id": "1", "dish_id": "chapati", "true_cooked_grams": 70.0, "portion_size": "medium"},
            {"image_id": "2", "dish_id": "idli", "true_cooked_grams": 120.0, "portion_size": "large"},
        ])
        self.assertEqual(len(eval_rows), 2)

        px_per_mm = estimate_px_per_mm_from_coin(100.0)
        self.assertAlmostEqual(px_per_mm, 4.0)

        # Tilted ellipse mask: semi-axes 100 x 50 -> tilt factor ~ 2.0
        yy, xx = np.ogrid[:300, :300]
        plate_mask = (((xx - 150) / 100.0) ** 2 + ((yy - 150) / 50.0) ** 2) <= 1.0
        tilt = fit_ellipse_tilt_factor(plate_mask.astype(np.uint8))
        self.assertAlmostEqual(tilt, 2.0, delta=0.1)

        food_mask = np.zeros((300, 300), dtype=np.uint8)
        food_mask[100:200, 100:200] = 1
        geo = estimate_grams_from_geometry("palak_paneer", food_mask, px_per_mm=px_per_mm, tilt_factor=1.0)
        low_b, high_b = geo["clamp_bounds_g"]
        self.assertTrue(low_b <= geo["predicted_grams"] <= high_b)

        synth_rgb = np.full((120, 120, 3), 240, dtype=np.uint8)
        synth_rgb[30:90, 30:90] = [180, 90, 40]
        seg = grabcut_segment_food(synth_rgb)
        self.assertGreater(int(np.count_nonzero(seg)), 0)

    def test_fusion_grid_search_and_bland_altman(self):
        grid = generate_simplex_grid(step=0.1)
        self.assertEqual(len(grid), 66)

        val_records = [
            {"dish_id": "biryani", "true_grams": 220.0, "prior_g": 225.0, "geometry_g": 210.0, "regression_g": 221.0, "pred_grams": 221.0},
            {"dish_id": "chapati", "true_grams": 70.0, "prior_g": 52.5, "geometry_g": 68.0, "regression_g": 70.5, "pred_grams": 70.5},
        ]
        search = grid_search_fusion_weights(val_records, step=0.1)
        self.assertEqual(search["grid_size"], 66)
        self.assertLess(search["best_portion_mae_g"], 2.0)

        unc = compute_category_uncertainty_pct(val_records, metadata=load_dish_metadata())
        self.assertIn("flat", unc)
        ba = compute_bland_altman_stats([100, 200, 300], [110, 190, 300])
        self.assertAlmostEqual(ba["bias"], 0.0)

    def test_benchmark_metrics_and_parsers(self):
        records = [
            {"true_kcal": 200.0, "pred_kcal": 210.0, "true_grams": 100.0, "pred_grams": 105.0, "portion_size": "small"},
            {"true_kcal": 400.0, "pred_kcal": 300.0, "true_grams": 200.0, "pred_grams": 150.0, "portion_size": "large"},
            {"true_kcal": 300.0, "pred_kcal": None, "portion_size": "large"},
        ]
        m = compute_benchmark_metrics(records)
        self.assertEqual(m["parse_failure_count"], 1)
        self.assertAlmostEqual(m["calorie_mae_kcal"], 55.0)
        self.assertAlmostEqual(m["within_20pct"], 50.0)
        by_size = breakdown_by_portion_size(records)
        self.assertIn("small", by_size)
        self.assertIn("large", by_size)

        self.assertIn("JSON", get_prompt("A"))
        self.assertIn("Identify the specific Indian dish", get_prompt("B"))

        fenced = '```json\n{"dish_name": "Idli", "estimated_portion_grams": 120, "calories_kcal": 180, "protein_g": 6, "carbohydrates_g": 36, "fat_g": 1}\n```'
        parsed_json = parse_llm_nutrition_response(fenced)
        self.assertTrue(parsed_json["ok"])
        self.assertEqual(parsed_json["parse_mode"], "json")
        self.assertEqual(parsed_json["calories_kcal"], 180.0)

        free_txt = "This looks like Masala Dosa. Portion size: 180g. Calories: 350 kcal. Protein: 8g, Carbs: 50g, Fat: 12g."
        parsed_txt = parse_llm_nutrition_response(free_txt)
        self.assertTrue(parsed_txt["ok"])
        self.assertEqual(parsed_txt["parse_mode"], "regex")
        self.assertEqual(parsed_txt["calories_kcal"], 350.0)
        self.assertEqual(parsed_txt["estimated_portion_grams"], 180.0)

        failed = parse_llm_nutrition_response("I cannot determine the dish from this image.")
        self.assertFalse(failed["ok"])

    def test_constrained_refiner_enforces_30pct_bounds(self):
        clamped_low, flag_low = clamp_adjustment_factor(0.2)
        clamped_high, flag_high = clamp_adjustment_factor(2.5)
        self.assertEqual(clamped_low, 0.70)
        self.assertEqual(clamped_high, 1.30)
        self.assertTrue(flag_low and flag_high)

        res = apply_constrained_refinement("palak_paneer", 200.0, llm_suggestion={"adjustment_factor": 3.0})
        self.assertEqual(res["refined_grams"], 260.0)
        self.assertTrue(res["refinement"]["was_clamped"])

        rule_res = apply_constrained_refinement("palak_paneer", 200.0, user_feedback="this was a small portion")
        self.assertEqual(rule_res["refined_grams"], 160.0)

    def test_fastapi_endpoints(self):
        route_paths = {route.path for route in app.routes}
        self.assertTrue({"/health", "/dishes", "/estimate", "/predict", "/refine"}.issubset(route_paths))

        h = health()
        self.assertEqual(h["status"], "ok")
        self.assertEqual(h["dishes_loaded"], 30)

        d = list_dishes()
        self.assertEqual(d["count"], 30)

        est = estimate_from_dish(EstimateRequest(dish_id="palak_paneer", grams=200.0))
        self.assertGreater(est["nutrition"]["kcal"], 0)

        with self.assertRaises(HTTPException):
            estimate_from_dish(EstimateRequest(dish_id="nonexistent_dish", grams=100.0))

        ref = refine_estimate(RefineRequest(dish_id="palak_paneer", current_grams=200.0, adjustment_factor=5.0))
        self.assertEqual(ref["refined_grams"], 260.0)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = os.path.join(tmp, "plate.jpg")
            img_arr = np.full((120, 120, 3), 230, dtype=np.uint8)
            img_arr[30:90, 30:90] = [40, 130, 50]
            Image.fromarray(img_arr).save(img_path, format="JPEG")
            pred = run_plate_prediction(img_path, dish_id_override="palak_paneer", use_geometry=True)
            self.assertEqual(pred["dish_id"], "palak_paneer")
            self.assertGreater(pred["estimated_grams"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
