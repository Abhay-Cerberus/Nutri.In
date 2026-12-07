"""Chiplonkar & Agte (2007) Moisture-Correction Replication on 3 Representative Dishes.

Demonstrates step-by-step raw-to-cooked moisture adjustment from:
  Chiplonkar & Agte (2007), Asia Pacific Journal of Clinical Nutrition, 16(2):227-239.

Compares:
  1. Unadjusted Raw-Sum Density (raw_kcal / raw_total_g * 100 — INDB-style without yield adjustment)
  2. Chiplonkar Moisture-Corrected Density (raw_kcal / cooked_total_g * 100)
  3. External Reference (INDB 2024) where available.

Note: Nutri.In cooked_total_g values are literature/culinary yield defaults until Stage 2 kitchen weighing.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from src.nutrition.nutrition import (
    _ingredient_nutrients,
    compute_cooked_per100g,
    compute_raw_totals,
    load_aux_fct,
    load_ifct,
    load_recipes,
)
from src.nutrition.sanity_check import load_reference_values


def worked_example(dish_id: str, recipes: dict, ifct: dict, aux_fct: dict, references: dict):
    """Print detailed Chiplonkar moisture-correction arithmetic for one dish."""
    dish = recipes[dish_id]

    print(f"\n{'='*80}")
    print(f"WORKED EXAMPLE: {dish['dish_name']} ({dish_id})")
    print(f"{'='*80}")
    print(f"Recipe Source: {dish['source']} | Confidence: {dish['confidence']}")
    print(f"Notes: {dish.get('notes', 'None')}")

    print("\nStep 1 - Raw Ingredients (Verified IFCT 2017 / UK CoFID 2021 / USDA FDC per 100 g)")
    print(f"{'Ingredient':<26} {'Source':<28} {'Raw(g)':>7} {'kcal':>7} {'P(g)':>6} {'C(g)':>6} {'F(g)':>6}")
    print("-" * 92)

    for ing in dish["ingredients"]:
        raw_g = ing["raw_g"]
        values = _ingredient_nutrients(ing, ifct, aux_fct)
        code = ing.get("ifct_code") or ing.get("fct_code") or "PROV"
        src_short = f"{values['source'].split('(')[0].strip()[:20]} [{code}]"
        print(
            f"  {ing['name']:<24} {src_short:<28} {raw_g:>7.0f} "
            f"{(values['kcal']/100)*raw_g:>7.1f} {(values['protein']/100)*raw_g:>6.1f} "
            f"{(values['carbs']/100)*raw_g:>6.1f} {(values['fat']/100)*raw_g:>6.1f}"
        )

    raw_totals = compute_raw_totals(dish, ifct, aux_fct)
    print("-" * 92)
    print(
        f"  {'TOTAL (raw ingredients)':<53} {dish['raw_total_g']:>7.0f} {raw_totals['kcal']:>7.1f} "
        f"{raw_totals['protein_g']:>6.1f} {raw_totals['carbs_g']:>6.1f} {raw_totals['fat_g']:>6.1f}"
    )

    mcf = dish["cooked_total_g"] / dish["raw_total_g"]
    raw_sum_per100g = raw_totals["kcal"] / dish["raw_total_g"] * 100.0
    per100g = compute_cooked_per100g(dish, ifct, aux_fct)

    print("\nStep 2 - Cooking & Moisture Correction Factor (MCF)")
    print(f"  Raw ingredient total (dry/moist, excluding added cooking water): {dish['raw_total_g']} g")
    print(f"  Estimated cooked weight:                                          {dish['cooked_total_g']} g")
    print(f"  MCF = cooked / raw = {mcf:.2f}x ({'water gained' if mcf > 1 else 'water lost'})")

    print("\nStep 3 - Chiplonkar Moisture Adjustment: cooked_per100g = raw_total * (100 / cooked_weight)")
    print(f"  Unadjusted raw-ingredient sum (no yield water): {raw_sum_per100g:>7.1f} kcal/100g")
    print(f"  Moisture-corrected (Chiplonkar method):         {per100g['kcal_per100g']:>7.1f} kcal/100g "
          f"(P={per100g['protein_per100g']:.1f}g, C={per100g['carbs_per100g']:.1f}g, F={per100g['fat_per100g']:.1f}g)")
    if dish_id in references:
        ref = references[dish_id]
        print(f"  External Reference ({ref['source']}):         {ref['kcal_per100g']:>7.1f} kcal/100g")

    return {
        "dish_id": dish_id,
        "dish_name": dish["dish_name"],
        "raw_sum_kcal_100g": round(raw_sum_per100g, 1),
        "cooked_per100g": per100g,
        "mcf": round(mcf, 2),
        "ref_kcal_100g": references[dish_id]["kcal_per100g"] if dish_id in references else None,
    }


if __name__ == "__main__":
    recipes = load_recipes()
    ifct = load_ifct()
    aux_fct = load_aux_fct()
    references = load_reference_values()

    print("CHIPLONKAR & AGTE (2007) METHOD REPLICATION - THREE WORKED EXAMPLES")
    print("Reference: Chiplonkar & Agte (2007), APJCN 16(2):227-239")
    print("Benchmark context: Chiplonkar & Agte reported ~3.07% energy / +/-5% macro agreement")
    print("between moisture-corrected FCT estimates and lab analysis on weighed foods.")

    examples = [
        ("aloo_paratha", "Flatbread"),
        ("palak_paneer", "Curry"),
        ("dal_khichdi", "Rice+Dal"),
    ]

    summary = []
    for dish_id, dtype in examples:
        res = worked_example(dish_id, recipes, ifct, aux_fct, references)
        res["type"] = dtype
        summary.append(res)

    print(f"\n\n{'='*86}")
    print("SUMMARY TABLE - Methods §3.4 Worked Examples")
    print(f"{'='*86}")
    print(f"{'Dish':<18} {'Type':<10} {'Raw-Sum':>9} {'Moisture-Corr':>14} {'INDB Ref':>10} {'MCF':>6} {'P/C/F (g/100g)':>18}")
    print("-" * 86)
    for s in summary:
        p100 = s["cooked_per100g"]
        ref_str = f"{s['ref_kcal_100g']:.1f}" if s["ref_kcal_100g"] is not None else "-"
        pcf = f"{p100['protein_per100g']:.1f}/{p100['carbs_per100g']:.1f}/{p100['fat_per100g']:.1f}"
        print(
            f"{s['dish_name']:<18} {s['type']:<10} {s['raw_sum_kcal_100g']:>9.1f} "
            f"{p100['kcal_per100g']:>14.1f} {ref_str:>10} {s['mcf']:>6.2f} {pcf:>18}"
        )
