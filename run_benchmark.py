"""Root reproducibility runner for Nutri.In deterministic audits, ablations, and Paper §4 benchmarks."""

import argparse
import csv
import json
import os
from typing import Any, Dict, List, Optional

from src.benchmark.compare_systems import (
    build_benchmark_comparison_table,
    format_markdown_benchmark_table,
    load_jsonl_predictions,
)
from src.benchmark.plots import plot_error_boxplot, plot_error_vs_portion_size
from src.benchmark.run_refiner_experiment import format_refiner_markdown, run_refiner_ablation
from src.models.run_stage4_ablation import run_stage4_ablation
from src.nutrition.sanity_check import run_sanity_check
from src.utils.audit_web_estimated import audit_web_estimated


def _discover_jsonl_systems(results_dir: str) -> Dict[str, str]:
    if not os.path.isdir(results_dir):
        return {}
    found: Dict[str, str] = {}
    for name in sorted(os.listdir(results_dir)):
        if name.endswith(".jsonl"):
            label = os.path.splitext(name)[0]
            found[label] = os.path.join(results_dir, name)
    return found


def run_benchmark_suite(
    run_stage1: bool = True,
    run_refiner: bool = True,
    run_stage4: bool = True,
    run_stage5: bool = True,
    run_web_audit: bool = False,
    force_web_audit: bool = False,
    stage4_csv: str = os.path.join("data", "processed", "stage4_val_predictions.csv"),
    results_dir: str = os.path.join("benchmark", "results"),
    processed_dir: str = os.path.join("data", "processed"),
    figures_dir: str = os.path.join("docs", "figures"),
    web_dir: str = os.path.join("data", "raw", "weighed_photos", "web_estimated"),
) -> Dict[str, Any]:
    """Execute available Nutri.In benchmark stages and return a structured status summary."""
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    summary: Dict[str, Any] = {}

    if run_stage1:
        flagged = run_sanity_check(write_report=True)
        summary["stage1_sanity_check"] = {
            "status": "completed",
            "flagged_count": len(flagged),
            "report_path": os.path.join(processed_dir, "stage1_sanity_check_report.md").replace("\\", "/"),
        }

    if run_web_audit:
        audit_json = os.path.join(processed_dir, "web_estimated_audit.json")
        csv_path = os.path.join(web_dir, "annotations.csv")
        if not os.path.isfile(csv_path):
            summary["web_estimated_audit"] = {"status": "pending", "reason": f"Missing {csv_path}"}
        elif os.path.isfile(audit_json) and not force_web_audit:
            with open(audit_json, "r", encoding="utf-8") as f:
                cached = json.load(f)
            summary["web_estimated_audit"] = {
                "status": "cached",
                "total_rows": cached.get("total_rows"),
                "exact_scope_matches_count": cached.get("exact_scope_matches_count"),
                "report_path": audit_json.replace("\\", "/"),
            }
        else:
            audit_res = audit_web_estimated(web_dir)
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump(audit_res, f, indent=2)
            summary["web_estimated_audit"] = {
                "status": "completed",
                "total_rows": audit_res["total_rows"],
                "exact_scope_matches_count": audit_res["exact_scope_matches_count"],
                "report_path": audit_json.replace("\\", "/"),
            }

    if run_refiner:
        ref_summary = run_refiner_ablation(use_synthetic_defaults=True)
        ref_json = os.path.join(processed_dir, "refiner_experiment_summary.json")
        ref_md = os.path.join(processed_dir, "refiner_experiment_summary.md")
        with open(ref_json, "w", encoding="utf-8") as f:
            json.dump(ref_summary, f, indent=2)
        with open(ref_md, "w", encoding="utf-8") as f:
            f.write(format_refiner_markdown(ref_summary))
        summary["stage5_refiner_ablation"] = {
            "status": "completed_synthetic_stress",
            "clamped_cases": ref_summary["clamped_cases"],
            "num_cases": ref_summary["num_cases"],
            "unconstrained_kcal_mae": ref_summary["variants"]["unconstrained_refiner"]["calorie_mae_kcal"],
            "constrained_kcal_mae": ref_summary["variants"]["constrained_refiner"]["calorie_mae_kcal"],
            "report_path": ref_md.replace("\\", "/"),
        }

    if run_stage4:
        if os.path.isfile(stage4_csv):
            with open(stage4_csv, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            stage4_res = run_stage4_ablation(rows, out_dir=processed_dir, figures_dir=figures_dir)
            summary["stage4_ablation"] = {
                "status": "completed",
                "best_weights": stage4_res["best_weights"],
                "ablation_md": stage4_res["ablation_md"].replace("\\", "/"),
                "failures_csv": stage4_res["failures_csv"].replace("\\", "/"),
            }
        else:
            summary["stage4_ablation"] = {
                "status": "pending",
                "reason": f"Missing {stage4_csv.replace(os.sep, '/')}; collect kitchen-scale photos and train Stage 4 first.",
            }

    if run_stage5:
        system_files = _discover_jsonl_systems(results_dir)
        if system_files:
            rows = build_benchmark_comparison_table(system_files)
            md_table = format_markdown_benchmark_table(rows)
            table_path = os.path.join(processed_dir, "benchmark_comparison_table.md")
            with open(table_path, "w", encoding="utf-8") as f:
                f.write("# Stage 5 System Comparison Table (Paper §4.3)\n\n" + md_table + "\n")

            system_records: Dict[str, List[Dict[str, Any]]] = {
                name: load_jsonl_predictions(path) for name, path in system_files.items()
            }
            boxplot_path = plot_error_boxplot(
                system_records,
                os.path.join(figures_dir, "benchmark_error_boxplot.png"),
            )
            generated_plots = [boxplot_path.replace("\\", "/")]
            if any(rec.get("portion_size") for recs in system_records.values() for rec in recs):
                size_plot = plot_error_vs_portion_size(
                    system_records,
                    os.path.join(figures_dir, "benchmark_error_vs_portion.png"),
                )
                generated_plots.append(size_plot.replace("\\", "/"))

            summary["stage5_benchmark_comparison"] = {
                "status": "completed",
                "systems": list(system_files.keys()),
                "table_path": table_path.replace("\\", "/"),
                "plots": generated_plots,
            }
        else:
            summary["stage5_benchmark_comparison"] = {
                "status": "pending",
                "reason": f"No .jsonl prediction files found in {results_dir.replace(os.sep, '/')}; run benchmark/evaluate_llms.py and pipeline inference on test photos.",
            }

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Nutri.In root reproducibility benchmark runner.")
    parser.add_argument("--stage1", action="store_true", help="Run Stage 1 INDB sanity check.")
    parser.add_argument("--audit-web", action="store_true", help="Include web_estimated image & scope audit.")
    parser.add_argument("--force-web-audit", action="store_true", help="Force re-running image hashing/blur scan for web_estimated.")
    parser.add_argument("--refiner", action="store_true", help="Run Stage 5 constrained vs unconstrained refiner stress experiment.")
    parser.add_argument("--stage4-ablation", action="store_true", help="Run Stage 4 fusion ablation if predictions CSV exists.")
    parser.add_argument("--stage5-compare", action="store_true", help="Aggregate JSONL predictions in benchmark/results/ if present.")
    parser.add_argument("--stage4-csv", default=os.path.join("data", "processed", "stage4_val_predictions.csv"))
    parser.add_argument("--results-dir", default=os.path.join("benchmark", "results"))
    args = parser.parse_args()

    explicit_any = any([args.stage1, args.audit_web, args.refiner, args.stage4_ablation, args.stage5_compare])
    summary = run_benchmark_suite(
        run_stage1=args.stage1 or not explicit_any,
        run_refiner=args.refiner or not explicit_any,
        run_stage4=args.stage4_ablation or not explicit_any,
        run_stage5=args.stage5_compare or not explicit_any,
        run_web_audit=args.audit_web or args.force_web_audit or not explicit_any,
        force_web_audit=args.force_web_audit,
        stage4_csv=args.stage4_csv,
        results_dir=args.results_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
