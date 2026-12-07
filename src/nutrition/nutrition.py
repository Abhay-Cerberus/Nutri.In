"""Nutrition calculation using per-ingredient FCT nutrients and recipe yield.

For each ingredient, the engine resolves IFCT 2017 Table 1 codes (`ifct_code`),
verified auxiliary CoFID/USDA codes (`fct_code`, for foods absent from IFCT
2017 such as edible oils, ghee, butter, cream, curd, besan, rice flour, and
garam masala), or explicitly marked provisional overrides. Raw nutrient totals
are scaled by (100 / cooked_total_g) following the moisture-adjustment formula
discussed by Chiplonkar and Agte (2007).
"""

import csv
import json
import math
import os
from typing import Any, Dict, List, Mapping, Optional

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
RECIPE_FILE = os.path.join(PROJECT_ROOT, "recipes", "recipes.json")
IFCT_FILE = os.path.join(PROJECT_ROOT, "recipes", "ifct_lookup.csv")
AUX_FCT_FILE = os.path.join(PROJECT_ROOT, "recipes", "cofid_usda_lookup.csv")


def load_recipes(filepath: str = RECIPE_FILE) -> Dict[str, Dict[str, Any]]:
    """Load the recipe table from JSON, indexed by dish_id."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    dishes = data.get("dishes")
    if not isinstance(dishes, list):
        raise ValueError("recipes.json must contain a 'dishes' list")

    indexed: Dict[str, Dict[str, Any]] = {}
    for dish in dishes:
        dish_id = dish.get("dish_id")
        if not dish_id:
            raise ValueError("Every recipe must have a non-empty dish_id")
        if dish_id in indexed:
            raise ValueError(f"Duplicate dish_id in recipes.json: {dish_id}")
        indexed[dish_id] = dish
    return indexed


def _load_fct_csv(filepath: str, code_col: str, default_source: str) -> Dict[str, Dict[str, Any]]:
    """Shared CSV loader for IFCT and auxiliary CoFID/USDA lookup tables."""
    table: Dict[str, Dict[str, Any]] = {}
    with open(filepath, "r", encoding="utf-8") as f:
        rows = (line for line in f if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(rows)
        required = {
            code_col,
            "food_name",
            "energy_kcal_per100g",
            "protein_g_per100g",
            "carbs_g_per100g",
            "fat_g_per100g",
        }
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                f"FCT CSV {filepath} is missing required columns: {sorted(required - set(reader.fieldnames or []))}"
            )
        for row in reader:
            code = row[code_col].strip()
            if not code:
                continue
            if code in table:
                raise ValueError(f"Duplicate FCT code in {filepath}: {code}")
            table[code] = {
                "food_name": row["food_name"],
                "kcal": float(row["energy_kcal_per100g"]),
                "protein": float(row["protein_g_per100g"]),
                "carbs": float(row["carbs_g_per100g"]),
                "fat": float(row["fat_g_per100g"]),
                "source": row.get("source", default_source),
                "pdf_page": row.get("pdf_page", ""),
            }
    return table


def load_ifct(filepath: str = IFCT_FILE) -> Dict[str, Dict[str, Any]]:
    """Load IFCT 2017 lookup rows from CSV, ignoring leading comment lines."""
    return _load_fct_csv(filepath, code_col="ifct_code", default_source="IFCT 2017")


def load_aux_fct(filepath: str = AUX_FCT_FILE) -> Dict[str, Dict[str, Any]]:
    """Load verified non-IFCT CoFID/USDA rows from CSV when present."""
    if not os.path.isfile(filepath):
        return {}
    return _load_fct_csv(filepath, code_col="fct_code", default_source="CoFID/USDA")


def _non_negative_number(value: Any, field: str) -> float:
    """Return a finite, non-negative number or raise a useful error."""
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return number


def _ingredient_nutrients(
    ingredient: Mapping[str, Any],
    ifct: Mapping[str, Any],
    aux_fct: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Resolve nutrient values from IFCT 2017, auxiliary CoFID/USDA, or explicit provisional override."""
    name = ingredient.get("name", "unnamed ingredient")
    ifct_code = ingredient.get("ifct_code")
    fct_code = ingredient.get("fct_code")
    is_provisional = False

    if ifct_code:
        if ifct_code not in ifct:
            raise ValueError(f"{name} references unknown IFCT code {ifct_code!r}")
        values = ifct[ifct_code]
        source = f"{values.get('source', 'IFCT 2017')} ({ifct_code})"
        if values.get("pdf_page"):
            source += f", PDF page {values['pdf_page']}"
        if ingredient.get("source_note"):
            is_provisional = True
    elif fct_code:
        if not aux_fct or fct_code not in aux_fct:
            raise ValueError(f"{name} references unknown auxiliary FCT code {fct_code!r}")
        values = aux_fct[fct_code]
        source = f"{values.get('source', 'CoFID/USDA')} ({fct_code})"
    else:
        values = ingredient.get("nutrition_per100g")
        source = ingredient.get("nutrition_source")
        if not isinstance(values, dict) or not source:
            raise ValueError(
                f"{name} needs a valid ifct_code, fct_code, or explicit nutrition_per100g override and source"
            )
        is_provisional = True

    return {
        "kcal": _non_negative_number(values.get("kcal"), f"{name} kcal"),
        "protein": _non_negative_number(values.get("protein"), f"{name} protein"),
        "carbs": _non_negative_number(values.get("carbs"), f"{name} carbs"),
        "fat": _non_negative_number(values.get("fat"), f"{name} fat"),
        "source": source,
        "source_note": ingredient.get("source_note", ""),
        "is_provisional": is_provisional,
    }


def compute_raw_totals(
    dish: Dict[str, Any],
    ifct: Optional[Mapping[str, Any]] = None,
    aux_fct: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute total raw nutrient contributions for a recipe."""
    if ifct is None:
        ifct = load_ifct()
    if aux_fct is None:
        aux_fct = load_aux_fct()

    ingredients = dish.get("ingredients")
    if not isinstance(ingredients, list) or not ingredients:
        raise ValueError(f"Recipe {dish.get('dish_id', '<unknown>')} has no ingredients")

    total_kcal = 0.0
    total_protein = 0.0
    total_carbs = 0.0
    total_fat = 0.0

    sources = set()
    provisional_ingredients = []

    for ing in ingredients:
        raw_g = _non_negative_number(ing.get("raw_g"), f"{ing.get('name', 'ingredient')} raw_g")
        values = _ingredient_nutrients(ing, ifct, aux_fct)
        total_kcal += (values["kcal"] / 100.0) * raw_g
        total_protein += (values["protein"] / 100.0) * raw_g
        total_carbs += (values["carbs"] / 100.0) * raw_g
        total_fat += (values["fat"] / 100.0) * raw_g
        sources.add(values["source"])
        if values["is_provisional"]:
            provisional_ingredients.append(ing.get("name", "unnamed ingredient"))

    return {
        "kcal": total_kcal,
        "protein_g": total_protein,
        "carbs_g": total_carbs,
        "fat_g": total_fat,
        "input_sources": sorted(sources),
        "provisional_ingredients": sorted(set(provisional_ingredients)),
    }


def compute_cooked_per100g(
    dish: Dict[str, Any],
    ifct: Optional[Mapping[str, Any]] = None,
    aux_fct: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute per-100g cooked nutrients via Chiplonkar moisture-correction scaling."""
    raw_totals = compute_raw_totals(dish, ifct, aux_fct)
    cooked_total = _non_negative_number(dish.get("cooked_total_g"), "cooked_total_g")
    if cooked_total == 0:
        raise ValueError(f"Recipe {dish.get('dish_id', '<unknown>')} must have cooked_total_g > 0")
    scale = 100.0 / cooked_total

    return {
        "kcal_per100g": round(raw_totals["kcal"] * scale, 1),
        "protein_per100g": round(raw_totals["protein_g"] * scale, 1),
        "carbs_per100g": round(raw_totals["carbs_g"] * scale, 1),
        "fat_per100g": round(raw_totals["fat_g"] * scale, 1),
        "input_sources": raw_totals["input_sources"],
        "provisional_ingredients": raw_totals["provisional_ingredients"],
    }


def compute_nutrition(
    dish_id: str,
    cooked_grams: float,
    recipes: Optional[Mapping[str, Any]] = None,
    uncertainty_pct: float = 25.0,
    ifct: Optional[Mapping[str, Any]] = None,
    aux_fct: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute nutrition from dish identification and cooked portion weight."""
    cooked_grams = _non_negative_number(cooked_grams, "cooked_grams")
    uncertainty_pct = _non_negative_number(uncertainty_pct, "uncertainty_pct")
    if uncertainty_pct > 100:
        raise ValueError("uncertainty_pct must be between 0 and 100")

    if recipes is None:
        recipes = load_recipes()

    if dish_id not in recipes:
        raise ValueError(f"Unknown dish_id: {dish_id}. Available: {list(recipes.keys())}")

    dish = recipes[dish_id]
    per100g = compute_cooked_per100g(dish, ifct, aux_fct)

    portion_scale = cooked_grams / 100.0
    kcal = per100g["kcal_per100g"] * portion_scale
    protein = per100g["protein_per100g"] * portion_scale
    carbs = per100g["carbs_per100g"] * portion_scale
    fat = per100g["fat_per100g"] * portion_scale

    factor = uncertainty_pct / 100.0
    kcal_low = kcal * (1 - factor)
    kcal_high = kcal * (1 + factor)
    grams_low = cooked_grams * (1 - factor)
    grams_high = cooked_grams * (1 + factor)

    return {
        "dish_id": dish_id,
        "dish_name": dish["dish_name"],
        "cooked_grams": cooked_grams,
        "kcal": round(kcal, 1),
        "protein_g": round(protein, 1),
        "carbs_g": round(carbs, 1),
        "fat_g": round(fat, 1),
        "kcal_per100g_cooked": per100g["kcal_per100g"],
        "protein_per100g_cooked": per100g["protein_per100g"],
        "carbs_per100g_cooked": per100g["carbs_per100g"],
        "fat_per100g_cooked": per100g["fat_per100g"],
        "kcal_range": (round(kcal_low, 1), round(kcal_high, 1)),
        "grams_range": (round(grams_low, 1), round(grams_high, 1)),
        "confidence": dish.get("confidence", "unknown"),
        "source": dish.get("source", "unknown"),
        "input_sources": per100g["input_sources"],
        "provisional_ingredients": per100g["provisional_ingredients"],
        "uncertainty_basis": (
            "Portion mass only; cooked yield uncertainty awaits Stage 2 weighed kitchen measurements."
        ),
    }


def compute_all_per100g(
    recipes: Optional[Mapping[str, Any]] = None,
    ifct: Optional[Mapping[str, Any]] = None,
    aux_fct: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Compute per-100g cooked values for ALL dishes."""
    if recipes is None:
        recipes = load_recipes()
    if ifct is None:
        ifct = load_ifct()
    if aux_fct is None:
        aux_fct = load_aux_fct()

    results = []
    for dish_id, dish in recipes.items():
        per100g = compute_cooked_per100g(dish, ifct, aux_fct)
        results.append({
            "dish_id": dish_id,
            "dish_name": dish["dish_name"],
            "kcal_per100g": per100g["kcal_per100g"],
            "protein_per100g": per100g["protein_per100g"],
            "carbs_per100g": per100g["carbs_per100g"],
            "fat_per100g": per100g["fat_per100g"],
            "raw_total_g": dish["raw_total_g"],
            "cooked_total_g": dish["cooked_total_g"],
            "mcf": dish["moisture_correction_factor"],
            "confidence": dish["confidence"],
            "source": dish["source"],
            "input_sources": per100g["input_sources"],
            "provisional_ingredients": per100g["provisional_ingredients"],
        })

    return results


if __name__ == "__main__":
    print("=" * 80)
    print("NUTRI.IN - Nutrition Engine - All 30 Dishes")
    print("=" * 80)

    recipes = load_recipes()
    print(f"\nLoaded {len(recipes)} recipes.\n")
    print(f"{'Dish':<25} {'kcal/100g':>10} {'P/100g':>8} {'C/100g':>8} {'F/100g':>8} {'Conf':>8}")
    print("-" * 75)

    for r in compute_all_per100g(recipes):
        print(
            f"{r['dish_name']:<25} {r['kcal_per100g']:>10.1f} {r['protein_per100g']:>8.1f} "
            f"{r['carbs_per100g']:>8.1f} {r['fat_per100g']:>8.1f} {r['confidence']:>8}"
        )
