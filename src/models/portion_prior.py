"""Stage 4 Prior-Only baseline: serving-size priors from recipes.json."""

import statistics
from typing import Any, Dict, List, Optional, Sequence

from src.nutrition.nutrition import compute_nutrition, load_ifct, load_recipes
from src.utils.dish_registry import load_dish_metadata


DEFAULT_UNIT_PREFERENCE = (
    "plate",
    "katori",
    "two_pieces",
    "three_pieces",
    "four_pieces",
    "two_puri_bhaji",
    "piece",
    "half_plate",
)


def get_prior_grams(
    dish: Dict[str, Any],
    unit: Optional[str] = None,
    mode: str = "median",
) -> float:
    """Return prior cooked grams for a dish from its serving_units."""
    serving_units = dish.get("serving_units") or {}
    if not serving_units:
        return float(dish["cooked_total_g"])

    if unit is not None:
        if unit not in serving_units:
            raise ValueError(f"Unknown serving unit {unit!r} for {dish['dish_id']}; available={list(serving_units)}")
        return float(serving_units[unit])

    if mode == "preferred":
        for candidate in DEFAULT_UNIT_PREFERENCE:
            if candidate in serving_units:
                return float(serving_units[candidate])

    values = [float(v) for v in serving_units.values()]
    return float(statistics.median(values))


def predict_prior_only(
    dish_id: str,
    recipes: Optional[Dict[str, Any]] = None,
    ifct: Optional[Dict[str, Any]] = None,
    unit: Optional[str] = None,
    mode: str = "median",
    uncertainty_pct: float = 25.0,
) -> Dict[str, Any]:
    """Predict portion grams and nutrition using only the dish serving-size prior."""
    if recipes is None:
        recipes = load_recipes()
    if dish_id not in recipes:
        raise ValueError(f"Unknown dish_id: {dish_id}")

    prior_g = round(get_prior_grams(recipes[dish_id], unit=unit, mode=mode), 1)
    nutrition = compute_nutrition(dish_id, prior_g, recipes=recipes, uncertainty_pct=uncertainty_pct, ifct=ifct)
    metadata = load_dish_metadata().get(dish_id, {})
    return {
        "dish_id": dish_id,
        "portion_category": metadata.get("portion_category", "unknown"),
        "predicted_grams": prior_g,
        "clamp_bounds_g": (round(prior_g * 0.6, 1), round(prior_g * 1.4, 1)),
        "nutrition": nutrition,
    }


def evaluate_prior_baseline(
    records: Sequence[Dict[str, Any]],
    recipes: Optional[Dict[str, Any]] = None,
    ifct: Optional[Dict[str, Any]] = None,
    mode: str = "median",
) -> List[Dict[str, Any]]:
    """Run the prior-only baseline across weighed validation/test annotation records."""
    if recipes is None:
        recipes = load_recipes()
    if ifct is None:
        ifct = load_ifct()

    outputs: List[Dict[str, Any]] = []
    for rec in records:
        dish_id = rec["dish_id"]
        true_grams = float(rec["true_cooked_grams"])
        pred_grams = get_prior_grams(recipes[dish_id], mode=mode)
        truth_nut = compute_nutrition(dish_id, true_grams, recipes=recipes, ifct=ifct)
        pred_nut = compute_nutrition(dish_id, pred_grams, recipes=recipes, ifct=ifct)
        outputs.append({
            "image_id": rec.get("image_id", ""),
            "dish_id": dish_id,
            "portion_size": rec.get("portion_size", ""),
            "true_grams": true_grams,
            "pred_grams": round(pred_grams, 1),
            "true_kcal": truth_nut["kcal"],
            "pred_kcal": pred_nut["kcal"],
            "true_protein_g": truth_nut["protein_g"],
            "pred_protein_g": pred_nut["protein_g"],
            "true_carbs_g": truth_nut["carbs_g"],
            "pred_carbs_g": pred_nut["carbs_g"],
            "true_fat_g": truth_nut["fat_g"],
            "pred_fat_g": pred_nut["fat_g"],
        })
    return outputs

