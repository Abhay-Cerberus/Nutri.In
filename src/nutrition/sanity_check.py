"""Stage 1 Sanity-Check Experiment: compare Nutri.In cooked per-100g vs INDB 2024 cooked references."""

import csv
import math
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)
from src.nutrition.nutrition import compute_all_per100g, load_aux_fct, load_ifct, load_recipes

REFERENCE_FILE = os.path.join(PROJECT_ROOT, "recipes", "reference_values.csv")
REPORT_FILE = os.path.join(PROJECT_ROOT, "data", "processed", "stage1_sanity_check_report.md")


def load_reference_values(filepath=REFERENCE_FILE):
    """Read sourced cooked-food references from recipes/reference_values.csv."""
    if not os.path.exists(filepath):
        return {}

    with open(filepath, "r", encoding="utf-8", newline="") as stream:
        lines = (line for line in stream if line.strip() and not line.lstrip().startswith("#"))
        reader = csv.DictReader(lines)
        required = {"dish_id", "kcal_per100g", "source", "reference_url"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Reference CSV must contain columns: {sorted(required)}")

        references = {}
        for row in reader:
            dish_id = (row.get("dish_id") or "").strip()
            kcal_text = (row.get("kcal_per100g") or "").strip()
            if not dish_id and not kcal_text:
                continue
            if not dish_id or not kcal_text:
                raise ValueError("Each reference row needs both dish_id and kcal_per100g")
            if not (row.get("source") or "").strip() or not (row.get("reference_url") or "").strip():
                raise ValueError(f"Reference for {dish_id} needs source and reference_url")
            if dish_id in references:
                raise ValueError(f"Duplicate reference row for {dish_id}")
            kcal = float(kcal_text)
            if not math.isfinite(kcal) or kcal <= 0:
                raise ValueError(f"Reference kcal_per100g for {dish_id} must be positive and finite")
            references[dish_id] = {
                "kcal_per100g": kcal,
                "source": row["source"].strip(),
                "reference_url": row["reference_url"].strip(),
                "notes": (row.get("notes") or "").strip(),
            }
    return references


def run_sanity_check(references=None, threshold_pct=25.0, write_report=True):
    """Compare Nutri.In estimates against sourced cooked-food references and log >25% discrepancies."""
    recipes = load_recipes()
    ifct = load_ifct()
    aux_fct = load_aux_fct()
    results = compute_all_per100g(recipes, ifct, aux_fct)
    if references is None:
        references = load_reference_values()

    print("SANITY CHECK - Nutri.In vs. Sourced References (kcal/100 g)")
    print("Note: Nutri.In applies Chiplonkar moisture correction + absorbed oil; INDB uses raw ingredient sums.")
    print(f"\n{'Dish':<22} {'Ours':>7} {'Ref':>7} {'Diff%':>8} {'Source':<18} {'Status':<20}")
    print("-" * 92)

    flagged = []
    compared_rows = []
    compared = 0
    for result in results:
        reference = references.get(result["dish_id"])
        if reference is None:
            print(f"{result['dish_name']:<22} {result['kcal_per100g']:>7.1f} {'-':>7} {'-':>8} {'-':<18} {'no direct INDB ref':<20}")
            compared_rows.append((result, None, None, "no direct INDB match"))
            continue

        ref_kcal = reference["kcal_per100g"]
        diff_pct = (result["kcal_per100g"] - ref_kcal) / ref_kcal * 100.0
        compared += 1
        is_flagged = abs(diff_pct) > threshold_pct
        status = "investigate (>25%)" if is_flagged else "within 25%"
        print(
            f"{result['dish_name']:<22} {result['kcal_per100g']:>7.1f} {ref_kcal:>7.1f} "
            f"{diff_pct:>+7.1f}% {reference['source']:<18} {status:<20}"
        )
        compared_rows.append((result, reference, diff_pct, status))
        if is_flagged:
            flagged.append({
                "dish_id": result["dish_id"],
                "dish": result["dish_name"],
                "ours": result["kcal_per100g"],
                "reference": ref_kcal,
                "difference_pct": round(diff_pct, 1),
                "source": reference["source"],
                "reference_url": reference["reference_url"],
                "notes": reference["notes"],
            })

    pending = len(results) - compared
    print("-" * 92)
    print(f"Compared: {compared}; no direct INDB match: {pending}; flagged above {threshold_pct:g}%: {len(flagged)}")

    if write_report and compared > 0:
        os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
        with open(REPORT_FILE, "w", encoding="utf-8") as f:
            f.write("# Stage 1 Sanity-Check Comparison Report (Paper §4.1)\n\n")
            f.write(f"- **Compared dishes:** {compared}/30 (`INDB 2024`, Vijayakumar et al., PMC11277795)\n")
            f.write(f"- **Within ±{threshold_pct:g}%:** {compared - len(flagged)}/{compared}\n")
            f.write(f"- **Flagged (> ±{threshold_pct:g}%):** {len(flagged)}/{compared}\n\n")
            f.write("| Dish | Nutri.In (kcal/100g) | Reference (kcal/100g) | Diff (%) | Reference Source | Status | Explanation / Variant Note |\n")
            f.write("|------|---------------------:|----------------------:|---------:|------------------|--------|----------------------------|\n")
            for result, reference, diff_pct, status in compared_rows:
                if reference is None:
                    f.write(f"| {result['dish_name']} | {result['kcal_per100g']:.1f} | — | — | — | no match | No exact single-dish match in INDB |\n")
                else:
                    f.write(
                        f"| {result['dish_name']} | {result['kcal_per100g']:.1f} | {reference['kcal_per100g']:.1f} | "
                        f"{diff_pct:+.1f}% | {reference['source']} | {status} | {reference['notes']} |\n"
                    )

    return flagged


if __name__ == "__main__":
    run_sanity_check()
