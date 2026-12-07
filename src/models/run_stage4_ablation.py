"""Stage 4 Ablation Runner: prior / +geometry / +regression / full fusion + worst-10 failure gallery."""

import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.benchmark.metrics import compute_benchmark_metrics
from src.models.portion_fusion import (
    compute_bland_altman_stats,
    compute_category_uncertainty_pct,
    fuse_portion_estimates,
    grid_search_fusion_weights,
    save_portion_diagnostic_plots,
)
from src.nutrition.nutrition import compute_nutrition, load_aux_fct, load_ifct, load_recipes


def _evaluate_variant(
    records: Sequence[Dict[str, Any]],
    pred_fn,
    recipes: Dict[str, Any],
    ifct: Dict[str, Any],
    aux_fct: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    eval_rows: List[Dict[str, Any]] = []
    for rec in records:
        dish_id = rec["dish_id"]
        true_g = float(rec["true_grams"])
        pred_g = float(pred_fn(rec))
        truth = compute_nutrition(dish_id, true_g, recipes=recipes, ifct=ifct, aux_fct=aux_fct)
        pred = compute_nutrition(dish_id, pred_g, recipes=recipes, ifct=ifct, aux_fct=aux_fct)
        eval_rows.append({
            "image_id": rec.get("image_id", ""),
            "dish_id": dish_id,
            "portion_size": rec.get("portion_size", ""),
            "true_grams": round(true_g, 1),
            "pred_grams": round(pred_g, 1),
            "true_kcal": truth["kcal"],
            "pred_kcal": pred["kcal"],
            "abs_kcal_err": round(abs(pred["kcal"] - truth["kcal"]), 1),
            "abs_gram_err": round(abs(pred_g - true_g), 1),
        })
    return compute_benchmark_metrics(eval_rows), eval_rows


def _optional_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def _normalize_ablation_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        row["true_grams"] = float(rec["true_grams"])
        row["prior_g"] = float(rec["prior_g"])
        row["geometry_g"] = _optional_float(rec.get("geometry_g"))
        row["regression_g"] = _optional_float(rec.get("regression_g"))
        normalized.append(row)
    return normalized


def run_stage4_ablation(
    records: Sequence[Dict[str, Any]],
    out_dir: str = os.path.join("data", "processed"),
    figures_dir: str = os.path.join("docs", "figures"),
    save_plots: bool = True,
) -> Dict[str, Any]:
    """Run Paper §4.2 Stage 4 ablation study, grid search, uncertainty bands, and failure gallery."""
    norm_records = _normalize_ablation_records(records)
    recipes = load_recipes()
    ifct = load_ifct()
    aux_fct = load_aux_fct()

    search = grid_search_fusion_weights(norm_records, step=0.1)
    best_w = search["best_weights"]

    variants = {
        "Prior only": lambda r: float(r["prior_g"]),
        "Prior + geometry": lambda r: fuse_portion_estimates(r["prior_g"], geometry_g=r["geometry_g"], regression_g=None, weights=(0.5, 0.5, 0.0)),
        "Prior + regression": lambda r: fuse_portion_estimates(r["prior_g"], geometry_g=None, regression_g=r["regression_g"], weights=(0.4, 0.0, 0.6)),
        "Full fusion (prior+geo+reg)": lambda r: fuse_portion_estimates(r["prior_g"], geometry_g=r["geometry_g"], regression_g=r["regression_g"], weights=best_w),
    }

    ablation_table: List[Dict[str, Any]] = []
    full_rows: List[Dict[str, Any]] = []
    for name, fn in variants.items():
        metrics, eval_rows = _evaluate_variant(norm_records, fn, recipes, ifct, aux_fct)
        ablation_table.append({
            "variant": name,
            "portion_mae_g": metrics["portion_mae_g"],
            "calorie_mae_kcal": metrics["calorie_mae_kcal"],
            "within_20pct": metrics["within_20pct"],
        })
        if name.startswith("Full fusion"):
            full_rows = eval_rows

    worst_10 = sorted(full_rows, key=lambda r: r["abs_kcal_err"], reverse=True)[:10]
    y_true = [r["true_grams"] for r in full_rows]
    y_pred = [r["pred_grams"] for r in full_rows]
    bland_altman = compute_bland_altman_stats(y_true, y_pred)
    category_uncertainty = compute_category_uncertainty_pct(full_rows)

    plot_paths = {}
    if save_plots:
        scatter_p, ba_p = save_portion_diagnostic_plots(y_true, y_pred, figures_dir, prefix="stage4_fusion")
        plot_paths = {"scatter": scatter_p, "bland_altman": ba_p}

    os.makedirs(out_dir, exist_ok=True)
    md_lines = [
        "# Stage 4 Portion Estimation Ablation Table (Paper §4.2)\n",
        f"- **Best fusion weights `(prior, geometry, regression)`:** `{best_w}`",
        f"- **Bland-Altman:** bias={bland_altman['bias']}g, LoA=[{bland_altman['loa_lower']}g, {bland_altman['loa_upper']}g]\n",
        "| Variant | Portion MAE (g) | Calorie MAE (kcal) | % within ±20% |",
        "|---|---:|---:|---:|",
    ]
    for row in ablation_table:
        md_lines.append(f"| {row['variant']} | {row['portion_mae_g']} | {row['calorie_mae_kcal']} | {row['within_20pct']}% |")

    md_path = os.path.join(out_dir, "stage4_ablation_table.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    failures_csv = os.path.join(out_dir, "stage4_worst10_failures.csv")
    with open(failures_csv, "w", encoding="utf-8", newline="") as f:
        fields = ["image_id", "dish_id", "portion_size", "true_grams", "pred_grams", "true_kcal", "pred_kcal", "abs_gram_err", "abs_kcal_err"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(worst_10)

    return {
        "best_weights": best_w,
        "ablation": ablation_table,
        "bland_altman": bland_altman,
        "category_uncertainty_pct": category_uncertainty,
        "worst_10": worst_10,
        "plots": plot_paths,
        "ablation_md": md_path,
        "failures_csv": failures_csv,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 4 ablation evaluation from precomputed predictions CSV.")
    parser.add_argument("--preds-csv", required=True, help="CSV with image_id,dish_id,portion_size,true_grams,prior_g,geometry_g,regression_g")
    parser.add_argument("--out-dir", default=os.path.join("data", "processed"))
    parser.add_argument("--figures-dir", default=os.path.join("docs", "figures"))
    args = parser.parse_args()

    with open(args.preds_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    result = run_stage4_ablation(rows, out_dir=args.out_dir, figures_dir=args.figures_dir)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
