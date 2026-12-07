"""Unified Stage 5 benchmark evaluation metrics for all systems (pipeline and LLMs)."""

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence


def compute_benchmark_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute unified portion, calorie, macro, and parse-failure metrics on prediction records.

    Each record should contain:
      true_kcal, pred_kcal (None if parse failure),
      optional true_grams, pred_grams,
      optional true_protein_g, pred_protein_g,
      optional true_carbs_g, pred_carbs_g,
      optional true_fat_g, pred_fat_g.
    """
    total = len(records)
    if total == 0:
        raise ValueError("Cannot compute benchmark metrics on empty record list")

    valid = [r for r in records if r.get("pred_kcal") is not None and math.isfinite(float(r["pred_kcal"]))]
    failures = total - len(valid)

    if not valid:
        return {
            "total_images": total,
            "parsed_count": 0,
            "parse_failure_count": failures,
            "parse_failure_rate_pct": 100.0,
            "calorie_mae_kcal": None,
            "calorie_mape_pct": None,
            "calorie_rmse_kcal": None,
            "within_20pct": 0.0,
            "within_100kcal": 0.0,
            "portion_mae_g": None,
            "protein_mae_g": None,
            "carbs_mae_g": None,
            "fat_mae_g": None,
        }

    abs_kcal_errs: List[float] = []
    sq_kcal_errs: List[float] = []
    ape_kcal: List[float] = []
    within_20 = 0
    within_100 = 0

    for rec in valid:
        t_kcal = float(rec["true_kcal"])
        p_kcal = float(rec["pred_kcal"])
        err = abs(p_kcal - t_kcal)
        abs_kcal_errs.append(err)
        sq_kcal_errs.append(err * err)
        if t_kcal > 0:
            pct = err / t_kcal * 100.0
            ape_kcal.append(pct)
            if pct <= 20.0:
                within_20 += 1
        if err <= 100.0:
            within_100 += 1

    def _optional_mae(true_key: str, pred_key: str) -> Optional[float]:
        errs = [
            abs(float(r[pred_key]) - float(r[true_key]))
            for r in valid
            if r.get(true_key) is not None and r.get(pred_key) is not None
        ]
        return round(sum(errs) / len(errs), 2) if errs else None

    n_val = len(valid)
    return {
        "total_images": total,
        "parsed_count": n_val,
        "parse_failure_count": failures,
        "parse_failure_rate_pct": round(failures / total * 100.0, 2),
        "calorie_mae_kcal": round(sum(abs_kcal_errs) / n_val, 2),
        "calorie_mape_pct": round(sum(ape_kcal) / len(ape_kcal), 2) if ape_kcal else None,
        "calorie_rmse_kcal": round(math.sqrt(sum(sq_kcal_errs) / n_val), 2),
        "within_20pct": round(within_20 / n_val * 100.0, 2),
        "within_100kcal": round(within_100 / n_val * 100.0, 2),
        "portion_mae_g": _optional_mae("true_grams", "pred_grams"),
        "protein_mae_g": _optional_mae("true_protein_g", "pred_protein_g"),
        "carbs_mae_g": _optional_mae("true_carbs_g", "pred_carbs_g"),
        "fat_mae_g": _optional_mae("true_fat_g", "pred_fat_g"),
    }


def breakdown_by_portion_size(records: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute unified benchmark metrics stratified by portion_size (small/medium/large)."""
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = str(rec.get("portion_size") or "unknown").lower()
        buckets[key].append(rec)
    return {size: compute_benchmark_metrics(group) for size, group in sorted(buckets.items())}

