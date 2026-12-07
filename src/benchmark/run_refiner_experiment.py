"""Stage 5 Refiner Experiment: compare unconstrained adjustments vs +/-30% constrained refinement."""

import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence

from src.benchmark.metrics import compute_benchmark_metrics
from src.benchmark.refiner import (
    MAX_ADJUSTMENT_FACTOR,
    MIN_ADJUSTMENT_FACTOR,
    apply_constrained_refinement,
)
from src.nutrition.nutrition import compute_nutrition, load_aux_fct, load_ifct, load_recipes

DEFAULT_STRESS_CASES: List[Dict[str, Any]] = [
    {
        "case_id": "over_est_small_bowl",
        "dish_id": "palak_paneer",
        "initial_pred_grams": 260.0,
        "true_grams": 200.0,
        "user_feedback": "this was a half portion",
        "unconstrained_factor": 0.50,
    },
    {
        "case_id": "under_est_extra_serving",
        "dish_id": "dal_khichdi",
        "initial_pred_grams": 200.0,
        "true_grams": 250.0,
        "user_feedback": "double serving",
        "unconstrained_factor": 2.00,
    },
    {
        "case_id": "noisy_huge_request_moderate_truth",
        "dish_id": "biryani",
        "initial_pred_grams": 240.0,
        "true_grams": 280.0,
        "user_feedback": "huge plate +80% more",
        "unconstrained_factor": 1.80,
    },
    {
        "case_id": "noisy_tiny_request_moderate_truth",
        "dish_id": "chana_masala",
        "initial_pred_grams": 210.0,
        "true_grams": 170.0,
        "user_feedback": "tiny mini portion -60%",
        "unconstrained_factor": 0.40,
    },
    {
        "case_id": "oil_prep_lighter",
        "dish_id": "aloo_gobi",
        "initial_pred_grams": 180.0,
        "true_grams": 155.0,
        "user_feedback": "made with less oil",
        "unconstrained_factor": 0.65,
    },
    {
        "case_id": "oil_prep_richer",
        "dish_id": "paneer_masala",
        "initial_pred_grams": 190.0,
        "true_grams": 225.0,
        "user_feedback": "extra creamy lots of butter",
        "unconstrained_factor": 1.45,
    },
    {
        "case_id": "chapati_slightly_smaller",
        "dish_id": "chapati",
        "initial_pred_grams": 80.0,
        "true_grams": 65.0,
        "user_feedback": "smaller phulka",
        "unconstrained_factor": 0.60,
    },
    {
        "case_id": "samosa_slightly_larger",
        "dish_id": "samosa",
        "initial_pred_grams": 110.0,
        "true_grams": 135.0,
        "user_feedback": "bigger piece than usual",
        "unconstrained_factor": 1.60,
    },
]


def _score_eval_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    metrics = compute_benchmark_metrics(rows)
    abs_kcal_errs = [abs(r["pred_kcal"] - r["true_kcal"]) for r in rows]
    metrics["max_kcal_error"] = round(max(abs_kcal_errs), 2) if abs_kcal_errs else None
    return metrics


def run_refiner_ablation(
    cases: Optional[Sequence[Dict[str, Any]]] = None,
    use_synthetic_defaults: bool = False,
) -> Dict[str, Any]:
    """Compare no-refinement, unconstrained adjustment, and [0.7, 1.3]-constrained refinement."""
    if cases is None:
        if not use_synthetic_defaults:
            raise ValueError("Pass weighed refiner cases or set use_synthetic_defaults=True for deterministic stress testing.")
        active_cases = list(DEFAULT_STRESS_CASES)
        source_mode = "synthetic_stress_cases"
    else:
        active_cases = list(cases)
        source_mode = "provided_cases"

    recipes = load_recipes()
    ifct = load_ifct()
    aux_fct = load_aux_fct()

    baseline_rows: List[Dict[str, Any]] = []
    unconstrained_rows: List[Dict[str, Any]] = []
    constrained_rows: List[Dict[str, Any]] = []
    per_case: List[Dict[str, Any]] = []
    clamped_count = 0

    for item in active_cases:
        dish_id = item["dish_id"]
        init_g = float(item["initial_pred_grams"])
        true_g = float(item["true_grams"])
        feedback = str(item.get("user_feedback", ""))
        raw_factor = max(0.05, float(item.get("unconstrained_factor", 1.0)))

        truth = compute_nutrition(dish_id, true_g, recipes=recipes, ifct=ifct, aux_fct=aux_fct)
        base_pred = compute_nutrition(dish_id, init_g, recipes=recipes, ifct=ifct, aux_fct=aux_fct)

        unc_g = round(init_g * raw_factor, 1)
        unc_pred = compute_nutrition(dish_id, unc_g, recipes=recipes, ifct=ifct, aux_fct=aux_fct)

        con_res = apply_constrained_refinement(
            dish_id=dish_id,
            current_grams=init_g,
            user_feedback=feedback,
            llm_suggestion={"adjustment_factor": raw_factor, "adjustment_type": "candidate_adjustment"},
            recipes=recipes,
            ifct=ifct,
        )
        if con_res["refinement"]["was_clamped"]:
            clamped_count += 1

        baseline_rows.append({"true_grams": true_g, "pred_grams": init_g, "true_kcal": truth["kcal"], "pred_kcal": base_pred["kcal"]})
        unconstrained_rows.append({"true_grams": true_g, "pred_grams": unc_g, "true_kcal": truth["kcal"], "pred_kcal": unc_pred["kcal"]})
        constrained_rows.append({"true_grams": true_g, "pred_grams": con_res["refined_grams"], "true_kcal": truth["kcal"], "pred_kcal": con_res["refined_kcal"]})

        per_case.append({
            "case_id": item.get("case_id", dish_id),
            "dish_id": dish_id,
            "true_grams": true_g,
            "initial_grams": init_g,
            "raw_factor": raw_factor,
            "clamped_factor": con_res["refinement"]["adjustment_factor"],
            "was_clamped": con_res["refinement"]["was_clamped"],
            "unconstrained_grams": unc_g,
            "constrained_grams": con_res["refined_grams"],
            "true_kcal": truth["kcal"],
            "unconstrained_kcal": unc_pred["kcal"],
            "constrained_kcal": con_res["refined_kcal"],
        })

    n = len(per_case)
    return {
        "source_mode": source_mode,
        "bounds": [MIN_ADJUSTMENT_FACTOR, MAX_ADJUSTMENT_FACTOR],
        "num_cases": n,
        "clamped_cases": clamped_count,
        "clamped_rate_pct": round(100.0 * clamped_count / n, 1) if n else 0.0,
        "variants": {
            "initial_unrefined": _score_eval_rows(baseline_rows),
            "unconstrained_refiner": _score_eval_rows(unconstrained_rows),
            "constrained_refiner": _score_eval_rows(constrained_rows),
        },
        "per_case": per_case,
    }


def format_refiner_markdown(summary: Dict[str, Any]) -> str:
    """Format refiner comparison results as a readable Markdown table."""
    lines = [
        "# Stage 5 Constrained Refiner Comparison\n",
        f"- **Source mode:** `{summary['source_mode']}`",
        f"- **Clamp bounds:** `{summary['bounds'][0]}x` to `{summary['bounds'][1]}x`",
        f"- **Clamped cases:** `{summary['clamped_cases']}/{summary['num_cases']}` ({summary['clamped_rate_pct']}%)\n",
        "| Variant | Portion MAE (g) | Calorie MAE (kcal) | Max Calorie Error (kcal) | % within ±20% |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = [
        ("initial_unrefined", "Initial estimate (no refiner)"),
        ("unconstrained_refiner", "Unconstrained refiner"),
        ("constrained_refiner", "Constrained refiner ([0.70, 1.30])"),
    ]
    for key, label in labels:
        m = summary["variants"][key]
        lines.append(
            f"| {label} | {m['portion_mae_g']} | {m['calorie_mae_kcal']} | {m['max_kcal_error']} | {m['within_20pct']}% |"
        )
    return "\n".join(lines) + "\n"


def load_cases_csv(csv_path: str) -> List[Dict[str, Any]]:
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run constrained vs unconstrained refiner ablation.")
    parser.add_argument("--cases-csv", default=None, help="CSV with dish_id,initial_pred_grams,true_grams,user_feedback,unconstrained_factor")
    parser.add_argument("--synthetic", action="store_true", help="Run built-in deterministic stress test cases.")
    parser.add_argument("--out-json", default=os.path.join("data", "processed", "refiner_experiment_summary.json"))
    parser.add_argument("--out-md", default=os.path.join("data", "processed", "refiner_experiment_summary.md"))
    args = parser.parse_args()

    cases = load_cases_csv(args.cases_csv) if args.cases_csv else None
    summary = run_refiner_ablation(cases=cases, use_synthetic_defaults=bool(args.synthetic or cases is None))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(format_refiner_markdown(summary))
    print(format_refiner_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
