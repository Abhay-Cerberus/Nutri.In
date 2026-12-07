"""Constrained Refiner: parses meal feedback and applies strictly bounded ±30% adjustments."""

import json
import re
from typing import Any, Dict, Optional, Tuple

from src.nutrition.nutrition import compute_nutrition, load_ifct, load_recipes

MIN_ADJUSTMENT_FACTOR = 0.70
MAX_ADJUSTMENT_FACTOR = 1.30

RULE_PATTERNS: Tuple[Tuple[str, str, float, str], ...] = (
    (r"\b(much\s+smaller|very\s+small|half\s+portion|tiny|mini)\b", "portion_decrease", 0.70, "User indicated a substantially smaller portion (-30% bound)."),
    (r"\b(small|smaller|less\s+portion|light|half|little\s+less)\b", "portion_decrease", 0.80, "User indicated a smaller portion (-20%)."),
    (r"\b(much\s+larger|very\s+large|huge|double|extra\s+large|full\s+heaping)\b", "portion_increase", 1.30, "User indicated a substantially larger portion (+30% bound)."),
    (r"\b(large|larger|big|bigger|more|extra\s+serving|heaping)\b", "portion_increase", 1.20, "User indicated a larger portion (+20%)."),
    (r"\b(less\s+oil|low\s+oil|less\s+ghee|no\s+butter|dry|steamed)\b", "preparation_change", 0.85, "User noted lighter oil/fat preparation (-15% effective adjustment)."),
    (r"\b(extra\s+oily|oily|lots\s+of\s+oil|extra\s+butter|extra\s+ghee|creamy)\b", "preparation_change", 1.18, "User noted richer oil/butter preparation (+18% effective adjustment)."),
)


def clamp_adjustment_factor(
    factor: float,
    min_factor: float = MIN_ADJUSTMENT_FACTOR,
    max_factor: float = MAX_ADJUSTMENT_FACTOR,
) -> Tuple[float, bool]:
    """Clamp factor strictly to [min_factor, max_factor] ([0.70, 1.30])."""
    val = float(factor)
    clamped = max(min_factor, min(max_factor, val))
    return round(clamped, 4), (clamped != val)


def parse_feedback_rule_based(user_feedback: str) -> Dict[str, Any]:
    """Deterministic fallback intent parser for user portion/preparation feedback."""
    text = (user_feedback or "").strip().lower()
    if not text:
        return {
            "adjustment_type": "no_change",
            "adjustment_factor": 1.0,
            "reasoning": "No feedback text provided.",
        }

    # Explicit percentage cue e.g. "+20%" or "-15%" or "50% more"
    pct_match = re.search(r"([+-]?\d+(?:\.\d+)?)\s*%", text)
    if pct_match:
        pct = float(pct_match.group(1))
        if pct < 0 or any(w in text for w in ("less", "smaller", "reduce", "minus")):
            raw_factor = 1.0 - abs(pct) / 100.0
            adj_type = "portion_decrease"
        else:
            raw_factor = 1.0 + abs(pct) / 100.0
            adj_type = "portion_increase"
        clamped, was_clamped = clamp_adjustment_factor(raw_factor)
        return {
            "adjustment_type": adj_type,
            "raw_adjustment_factor": round(raw_factor, 4),
            "adjustment_factor": clamped,
            "was_clamped": was_clamped,
            "reasoning": f"Parsed explicit percentage ({pct}%) with [0.7, 1.3] safety bounds.",
        }

    for pattern, adj_type, factor, reason in RULE_PATTERNS:
        if re.search(pattern, text):
            clamped, was_clamped = clamp_adjustment_factor(factor)
            return {
                "adjustment_type": adj_type,
                "raw_adjustment_factor": factor,
                "adjustment_factor": clamped,
                "was_clamped": was_clamped,
                "reasoning": reason,
            }

    return {
        "adjustment_type": "no_change",
        "raw_adjustment_factor": 1.0,
        "adjustment_factor": 1.0,
        "was_clamped": False,
        "reasoning": "Feedback did not specify a recognized portion or preparation change.",
    }


def apply_constrained_refinement(
    dish_id: str,
    current_grams: float,
    user_feedback: str = "",
    llm_suggestion: Optional[Dict[str, Any]] = None,
    recipes: Optional[Dict[str, Any]] = None,
    ifct: Optional[Dict[str, Any]] = None,
    uncertainty_pct: float = 25.0,
) -> Dict[str, Any]:
    """Apply a bounded ±30% adjustment to cooked_grams and recompute IFCT-backed nutrition."""
    if recipes is None:
        recipes = load_recipes()
    if ifct is None:
        ifct = load_ifct()

    if llm_suggestion is not None and "adjustment_factor" in llm_suggestion:
        raw_factor = float(llm_suggestion["adjustment_factor"])
        clamped, was_clamped = clamp_adjustment_factor(raw_factor)
        intent = {
            "adjustment_type": llm_suggestion.get("adjustment_type", "portion_adjustment"),
            "raw_adjustment_factor": raw_factor,
            "adjustment_factor": clamped,
            "was_clamped": was_clamped,
            "reasoning": llm_suggestion.get("reasoning", "Parsed from LLM suggestion and clamped to [0.7, 1.3]."),
        }
    else:
        intent = parse_feedback_rule_based(user_feedback)

    baseline = compute_nutrition(dish_id, current_grams, recipes=recipes, uncertainty_pct=uncertainty_pct, ifct=ifct)
    refined_grams = round(float(current_grams) * intent["adjustment_factor"], 1)
    refined = compute_nutrition(dish_id, refined_grams, recipes=recipes, uncertainty_pct=uncertainty_pct, ifct=ifct)

    return {
        "dish_id": dish_id,
        "previous_grams": round(float(current_grams), 1),
        "refined_grams": refined_grams,
        "previous_kcal": baseline["kcal"],
        "refined_kcal": refined["kcal"],
        "refinement": intent,
        "nutrition": refined,
    }


def format_refiner_prompt(dish_name: str, estimated_grams: float, calories: float, user_feedback: str) -> str:
    """Format the constrained refiner prompt from benchmark/PROMPTS.md."""
    return (
        f'The user has provided feedback about their meal: "{user_feedback}"\n\n'
        f"Current estimate:\n"
        f"- Dish: {dish_name}\n"
        f"- Portion: {estimated_grams}g\n"
        f"- Calories: {calories} kcal\n\n"
        "Parse the user's intent and suggest an adjustment. Respond in JSON:\n"
        + json.dumps({
            "adjustment_type": "portion_increase|portion_decrease|preparation_change|no_change",
            "adjustment_factor": "<float between 0.7 and 1.3>",
            "reasoning": "<explanation>",
        }, indent=2)
    )

