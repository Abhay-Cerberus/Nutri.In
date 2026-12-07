"""Paper §4 & §5 visualization helpers: error boxplots, portion-size breakdowns, and qualitative panels."""

import os
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageOps

from src.benchmark.metrics import breakdown_by_portion_size


def _ensure_parent(out_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def _extract_abs_kcal_errors(records: Sequence[Dict[str, Any]], metric_key: str) -> List[float]:
    errors: List[float] = []
    for rec in records:
        if metric_key in rec and rec[metric_key] is not None:
            errors.append(float(rec[metric_key]))
        elif rec.get("pred_kcal") is not None and rec.get("true_kcal") is not None:
            errors.append(abs(float(rec["pred_kcal"]) - float(rec["true_kcal"])))
    return errors


def plot_error_boxplot(
    system_records: Dict[str, Sequence[Dict[str, Any]]],
    out_path: str,
    metric_key: str = "abs_kcal_err",
    title: Optional[str] = None,
) -> str:
    """Plot per-system distribution of absolute calorie errors as a boxplot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not system_records:
        raise ValueError("system_records cannot be empty")

    labels: List[str] = []
    series: List[List[float]] = []
    for sys_name, records in system_records.items():
        errs = _extract_abs_kcal_errors(records, metric_key=metric_key)
        labels.append(sys_name)
        series.append(errs if errs else [0.0])

    _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(max(6.5, len(labels) * 1.4), 5.0))
    ax.boxplot(series, showfliers=True)
    ax.set_xticklabels(labels, rotation=18)
    ax.set_ylabel("Absolute Calorie Error (kcal)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_error_vs_portion_size(
    system_records: Dict[str, Sequence[Dict[str, Any]]],
    out_path: str,
    title: Optional[str] = None,
) -> str:
    """Plot Calorie MAE grouped by true portion_size (small / medium / large) across systems."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not system_records:
        raise ValueError("system_records cannot be empty")

    breakdowns: Dict[str, Dict[str, Dict[str, Any]]] = {
        sys_name: breakdown_by_portion_size(records) for sys_name, records in system_records.items()
    }
    preferred_order = ["small", "medium", "large"]
    all_sizes_set = {sz for bd in breakdowns.values() for sz in bd.keys()}
    sizes = [s for s in preferred_order if s in all_sizes_set] + sorted(all_sizes_set - set(preferred_order))
    if not sizes:
        raise ValueError("No valid portion_size entries found in records")

    systems = list(system_records.keys())
    x = np.arange(len(sizes), dtype=float)
    width = 0.8 / max(1, len(systems))

    _ensure_parent(out_path)
    fig, ax = plt.subplots(figsize=(max(7.0, len(sizes) * 2.0), 5.0))
    for idx, sys_name in enumerate(systems):
        vals = [
            float((breakdowns[sys_name].get(sz) or {}).get("calorie_mae_kcal") or 0.0)
            for sz in sizes
        ]
        offset = (idx - (len(systems) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width, label=sys_name)

    ax.set_xticks(x)
    ax.set_xticklabels([s.title() for s in sizes])
    ax.set_ylabel("Calorie MAE (kcal)")
    ax.set_title(title or "Calorie MAE vs. Portion Size")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def save_qualitative_panel(
    samples: Sequence[Dict[str, Any]],
    out_path: str,
    max_items: int = 6,
) -> str:
    """Render up to 6 plate images with ground truth vs system predictions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = list(samples)[:max_items]
    if not chosen:
        raise ValueError("samples cannot be empty")

    cols = min(3, len(chosen))
    rows = int(np.ceil(len(chosen) / cols))
    _ensure_parent(out_path)

    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.3 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx >= len(chosen):
            ax.axis("off")
            continue
        item = chosen[idx]
        img_path = item["image_path"]
        with Image.open(img_path) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
        ax.imshow(rgb)
        ax.axis("off")

        dish = item.get("dish_id", "unknown")
        truth_g = item.get("true_grams", "?")
        truth_kcal = item.get("true_kcal", "?")
        preds = item.get("predictions", {})
        pred_lines = [f"{k}: {v}" for k, v in preds.items()]
        subtitle = f"{dish}\nTrue: {truth_g}g | {truth_kcal} kcal"
        if pred_lines:
            subtitle += "\n" + " | ".join(pred_lines)
        ax.set_title(subtitle, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path
