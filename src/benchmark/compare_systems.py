"""Stage 5 Master Comparison: aggregate Prior-only, Pipeline, GPT-4o, and Gemini JSONL outputs."""

import json
import os
from typing import Any, Dict, List

from src.benchmark.metrics import breakdown_by_portion_size, compute_benchmark_metrics


def load_jsonl_predictions(filepath: str) -> List[Dict[str, Any]]:
    """Load standardized prediction records from a JSONL file."""
    records: List[Dict[str, Any]] = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_benchmark_comparison_table(system_files: Dict[str, str]) -> List[Dict[str, Any]]:
    """Compute unified benchmark metrics and portion-size breakdown across multiple systems."""
    summary_rows: List[Dict[str, Any]] = []
    for system_name, path in system_files.items():
        if not os.path.isfile(path):
            continue
        records = load_jsonl_predictions(path)
        overall = compute_benchmark_metrics(records)
        by_size = breakdown_by_portion_size(records)
        summary_rows.append({
            "system": system_name,
            **overall,
            "by_portion_size": by_size,
        })
    return summary_rows


def format_markdown_benchmark_table(summary_rows: List[Dict[str, Any]]) -> str:
    """Render Paper Table §4.3 markdown from system summary rows."""
    lines = [
        "| System | Parsed | Calorie MAE (kcal) | MAPE (%) | RMSE (kcal) | % within ±20% | Portion MAE (g) |",
        "|--------|--------|--------------------|----------|-------------|---------------|-----------------|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['system']} | {row['parsed_count']}/{row['total_images']} | "
            f"{row['calorie_mae_kcal']} | {row['calorie_mape_pct']} | {row['calorie_rmse_kcal']} | "
            f"{row['within_20pct']}% | {row['portion_mae_g']} |"
        )
    return "\n".join(lines)

