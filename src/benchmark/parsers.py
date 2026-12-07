"""Prompt templates and robust response parsers for Stage 5 multimodal LLM evaluation."""

import json
import re
from typing import Any, Dict, Optional

VARIANT_A_PROMPT = """You are a nutrition estimation assistant. Analyze this food image and provide your estimate in the following JSON format:

{
  "dish_name": "<identified dish>",
  "estimated_portion_grams": <number>,
  "calories_kcal": <number>,
  "protein_g": <number>,
  "carbohydrates_g": <number>,
  "fat_g": <number>,
  "confidence": "<low/medium/high>",
  "reasoning": "<brief explanation>"
}

Be specific about the Indian dish you identify. State your assumed portion size explicitly."""

VARIANT_B_PROMPT = (
    "Estimate the calories, protein, carbohydrates, and fat in this food image, "
    "stating your assumed portion size in grams. Identify the specific Indian dish "
    "and explain your reasoning."
)


def get_prompt(variant: str = "A") -> str:
    """Return canonical prompt template matching benchmark/PROMPTS.md."""
    v = variant.strip().upper()
    if v == "A":
        return VARIANT_A_PROMPT
    if v == "B":
        return VARIANT_B_PROMPT
    raise ValueError(f"Unknown prompt variant {variant!r}; expected 'A' or 'B'")


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract and parse the first JSON object from free or fenced LLM output."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates = [fenced.group(1)] if fenced else []

    brace_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if brace_match:
        candidates.append(brace_match.group(0))

    for candidate in candidates:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"(-?\d+(?:\.\d+)?)", val)
        if m:
            return float(m.group(1))
    return None


def _regex_extract_field(text: str, patterns) -> Optional[float]:
    for pat in patterns:
        m = re.search(pat, text, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def parse_llm_nutrition_response(raw_text: str) -> Dict[str, Any]:
    """Parse structured JSON or free-text LLM output into standardized nutrition fields."""
    if not raw_text or not raw_text.strip():
        return {"ok": False, "parse_mode": "empty", "error": "empty_response"}

    obj = _extract_first_json_object(raw_text)
    if obj is not None:
        kcal = _to_float(obj.get("calories_kcal", obj.get("calories")))
        grams = _to_float(obj.get("estimated_portion_grams", obj.get("portion_grams")))
        protein = _to_float(obj.get("protein_g", obj.get("protein")))
        carbs = _to_float(obj.get("carbohydrates_g", obj.get("carbs_g", obj.get("carbs"))))
        fat = _to_float(obj.get("fat_g", obj.get("fat")))
        if kcal is not None and kcal >= 0:
            return {
                "ok": True,
                "parse_mode": "json",
                "dish_name": str(obj.get("dish_name", "")).strip(),
                "estimated_portion_grams": grams,
                "calories_kcal": kcal,
                "protein_g": protein,
                "carbohydrates_g": carbs,
                "fat_g": fat,
                "confidence": str(obj.get("confidence", "")).strip(),
                "reasoning": str(obj.get("reasoning", "")).strip(),
            }

    # Regex fallback for Variant B free-text responses
    kcal = _regex_extract_field(raw_text, [
        r"(?:calories|energy)\s*[:\-~≈is]*\s*(\d+(?:\.\d+)?)\s*(?:kcal|cal)?",
        r"(\d+(?:\.\d+)?)\s*(?:kcal|calories)\b",
    ])
    grams = _regex_extract_field(raw_text, [
        r"(?:portion(?:\s*size)?|weight|serving)\s*[:\-~≈is]*\s*(\d+(?:\.\d+)?)\s*(?:g|grams)\b",
        r"(\d+(?:\.\d+)?)\s*(?:g|grams)\b",
    ])
    protein = _regex_extract_field(raw_text, [r"protein\s*[:\-~≈is]*\s*(\d+(?:\.\d+)?)\s*g?"])
    carbs = _regex_extract_field(raw_text, [r"(?:carbohydrates|carbs)\s*[:\-~≈is]*\s*(\d+(?:\.\d+)?)\s*g?"])
    fat = _regex_extract_field(raw_text, [r"\bfat\s*[:\-~≈is]*\s*(\d+(?:\.\d+)?)\s*g?"])

    if kcal is not None and kcal >= 0:
        return {
            "ok": True,
            "parse_mode": "regex",
            "dish_name": "",
            "estimated_portion_grams": grams,
            "calories_kcal": kcal,
            "protein_g": protein,
            "carbohydrates_g": carbs,
            "fat_g": fat,
            "confidence": "",
            "reasoning": raw_text.strip(),
        }

    return {"ok": False, "parse_mode": "failed", "error": "could_not_extract_calories"}

