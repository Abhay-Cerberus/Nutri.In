"""Tests for IFCT/CoFID/USDA loading, moisture adjustment, sanity references, and deterministic nutrition calculation."""

import os
import sys
import unittest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.nutrition.nutrition import (
    compute_all_per100g,
    compute_cooked_per100g,
    compute_nutrition,
    compute_raw_totals,
    load_aux_fct,
    load_ifct,
    load_recipes,
)
from src.nutrition.sanity_check import load_reference_values, run_sanity_check


class NutritionEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recipes = load_recipes()
        cls.ifct = load_ifct()
        cls.aux_fct = load_aux_fct()

    def test_loads_all_frozen_dishes(self):
        expected = {
            "aloo_gobi", "aloo_mutter", "palak_paneer", "paneer_masala",
            "chana_masala", "bhindi_masala", "anda_curry", "fish_curry",
            "rajma_chawal", "biryani", "dal_khichdi", "navratan_korma",
            "chapati", "aloo_paratha", "chole_bhature", "puri_bhaji",
            "garlic_naan", "amritsari_kulcha", "masala_dosa", "idli",
            "medu_vada", "uttapam", "poha", "samosa", "vada_pav",
            "pav_bhaji", "dhokla", "onion_pakoda", "seekh_kebab",
            "hara_bhara_kabab",
        }
        self.assertEqual(set(self.recipes), expected)

    def test_ifct_and_aux_lookups_verified(self):
        self.assertEqual(len(self.ifct), 52)
        self.assertEqual(len(self.aux_fct), 15)
        self.assertAlmostEqual(self.ifct["A015"]["kcal"], 356.4)
        self.assertAlmostEqual(self.ifct["L003"]["protein"], 18.86)
        self.assertAlmostEqual(self.ifct["M004"]["kcal"], 147.7)
        self.assertEqual(self.ifct["A015"]["pdf_page"], "41")
        self.assertAlmostEqual(self.aux_fct["A504"]["kcal"], 353.0)
        self.assertAlmostEqual(self.aux_fct["T508"]["kcal"], 899.0)

    def test_every_recipe_ingredient_resolves_to_verified_fct(self):
        for dish_id, dish in self.recipes.items():
            self.assertEqual(dish["confidence"], "medium", dish_id)
            for ingredient in dish["ingredients"]:
                if ingredient.get("ifct_code"):
                    self.assertIn(ingredient["ifct_code"], self.ifct, dish_id)
                else:
                    self.assertIn(ingredient.get("fct_code"), self.aux_fct, f"{dish_id}:{ingredient['name']}")

    def test_recipe_weights_and_yield_factors_are_consistent(self):
        for dish_id, dish in self.recipes.items():
            raw_total = sum(ingredient["raw_g"] for ingredient in dish["ingredients"])
            self.assertAlmostEqual(dish["raw_total_g"], raw_total, msg=dish_id)
            expected_mcf = dish["cooked_total_g"] / raw_total
            self.assertAlmostEqual(dish["moisture_correction_factor"], expected_mcf, delta=0.011, msg=dish_id)

    def test_raw_totals_resolve_values_from_ifct_lookup(self):
        dish = {
            "dish_id": "one_hundred_grams_rice",
            "ingredients": [{"name": "Rice", "raw_g": 100, "ifct_code": "A015"}],
        }
        totals = compute_raw_totals(dish, self.ifct, self.aux_fct)
        self.assertAlmostEqual(totals["kcal"], 356.4)
        self.assertAlmostEqual(totals["protein_g"], 7.94)
        self.assertAlmostEqual(totals["carbs_g"], 78.24)
        self.assertAlmostEqual(totals["fat_g"], 0.52)

    def test_moisture_adjustment_formula(self):
        dish = {
            "dish_id": "test_recipe",
            "cooked_total_g": 200,
            "ingredients": [{"name": "Rice", "raw_g": 100, "ifct_code": "A015"}],
        }
        values = compute_cooked_per100g(dish, self.ifct, self.aux_fct)
        self.assertAlmostEqual(values["kcal_per100g"], 178.2)
        self.assertAlmostEqual(values["protein_per100g"], 4.0)
        self.assertAlmostEqual(values["carbs_per100g"], 39.1)
        self.assertAlmostEqual(values["fat_per100g"], 0.3)

    def test_sourced_recipe_output_fields_and_uncertainty(self):
        result = compute_nutrition("chapati", 35, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        self.assertTrue(95 < result["kcal"] < 120)
        self.assertEqual(result["confidence"], "medium")
        self.assertEqual(result["provisional_ingredients"], [])
        self.assertIn("Stage 2 weighed kitchen measurements", result["uncertainty_basis"])

    def test_computation_is_linear_and_zero_portion_is_zero(self):
        one = compute_nutrition("idli", 100, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        two = compute_nutrition("idli", 200, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        zero = compute_nutrition("idli", 0, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        self.assertAlmostEqual(two["kcal"], 2 * one["kcal"], delta=0.2)
        self.assertEqual(zero["kcal"], 0.0)
        self.assertEqual(zero["protein_g"], 0.0)

    def test_unknown_dish_and_invalid_portion_raise(self):
        with self.assertRaises(ValueError):
            compute_nutrition("unknown", 100, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        with self.assertRaises(ValueError):
            compute_nutrition("idli", -1, self.recipes, ifct=self.ifct, aux_fct=self.aux_fct)
        with self.assertRaises(ValueError):
            compute_nutrition("idli", 100, self.recipes, uncertainty_pct=101, ifct=self.ifct, aux_fct=self.aux_fct)

    def test_invalid_cooked_yield_raises(self):
        dish = {
            "dish_id": "bad_yield",
            "cooked_total_g": 0,
            "ingredients": [{"name": "Rice", "raw_g": 100, "ifct_code": "A015"}],
        }
        with self.assertRaises(ValueError):
            compute_cooked_per100g(dish, self.ifct, self.aux_fct)

    def test_compute_all_returns_every_dish(self):
        self.assertEqual(len(compute_all_per100g(self.recipes, self.ifct, self.aux_fct)), len(self.recipes))

    def test_sanity_references_are_sourced_and_comparable(self):
        refs = load_reference_values()
        self.assertGreaterEqual(len(refs), 25)
        for dish_id, ref in refs.items():
            self.assertIn("INDB 2024", ref["source"], dish_id)
            self.assertTrue(ref["reference_url"].startswith("https://"), dish_id)
        flagged = run_sanity_check(references=refs, write_report=False)
        self.assertIsInstance(flagged, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
