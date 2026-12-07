"""Stage 4 Fusion, Grid Search, Empirical Uncertainty Ranges, and Bland-Altman Diagnostics."""

import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.utils.dish_registry import load_dish_metadata


def fuse_portion_estimates(
    prior_g: float,
    geometry_g: Optional[float] = None,
    regression_g: Optional[float] = None,
    weights: Tuple[float, float, float] = (0.3, 0.3, 0.4),
) -> float:
    """Combine available portion estimates with normalized weights."""
    components = [
        (prior_g, weights[0]),
        (geometry_g, weights[1]),
        (regression_g, weights[2]),
    ]
    active = [(val, w) for val, w in components if val is not None and w > 0]
    if not active:
        return float(prior_g)
    total_w = sum(w for _, w in active)
    return float(sum(val * (w / total_w) for val, w in active))


def generate_simplex_grid(step: float = 0.1) -> List[Tuple[float, float, float]]:
    """Generate (w1, w2, w3) simplex grid points summing to 1.0 (66 combos for step=0.1)."""
    steps = int(round(1.0 / step))
    grid: List[Tuple[float, float, float]] = []
    for i in range(steps + 1):
        for j in range(steps + 1 - i):
            k = steps - i - j
            grid.append((round(i * step, 4), round(j * step, 4), round(k * step, 4)))
    return grid


def grid_search_fusion_weights(
    records: Sequence[Dict[str, Any]],
    step: float = 0.1,
) -> Dict[str, Any]:
    """Tune (w_prior, w_geometry, w_regression) on validation records to minimize portion MAE."""
    if not records:
        raise ValueError("records must be non-empty")

    grid = generate_simplex_grid(step=step)
    results = []
    for w1, w2, w3 in grid:
        abs_errs = []
        for rec in records:
            pred = (
                w1 * float(rec["prior_g"])
                + w2 * float(rec["geometry_g"])
                + w3 * float(rec["regression_g"])
            )
            abs_errs.append(abs(pred - float(rec["true_grams"])))
        mae = float(np.mean(abs_errs))
        results.append({"weights": (w1, w2, w3), "portion_mae_g": round(mae, 3)})

    results.sort(key=lambda r: r["portion_mae_g"])
    return {
        "best_weights": results[0]["weights"],
        "best_portion_mae_g": results[0]["portion_mae_g"],
        "grid_size": len(grid),
        "top5": results[:5],
    }


def compute_category_uncertainty_pct(
    records: Sequence[Dict[str, Any]],
    quantile: float = 0.80,
    min_pct: float = 10.0,
    max_pct: float = 45.0,
    metadata: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """Compute empirical ±X% residual envelope per portion category from validation errors."""
    meta = metadata or load_dish_metadata()
    pct_errs_by_cat: Dict[str, List[float]] = defaultdict(list)

    for rec in records:
        true_g = float(rec["true_grams"])
        if true_g <= 0:
            continue
        pred_g = float(rec["pred_grams"])
        cat = meta.get(rec["dish_id"], {}).get("portion_category", "unknown")
        pct_errs_by_cat[cat].append(abs(pred_g - true_g) / true_g * 100.0)

    out: Dict[str, float] = {}
    for cat, errs in sorted(pct_errs_by_cat.items()):
        q_val = float(np.quantile(errs, quantile))
        out[cat] = round(max(min_pct, min(max_pct, q_val)), 1)
    return out


def compute_bland_altman_stats(
    y_true: Sequence[float],
    y_pred: Sequence[float],
) -> Dict[str, float]:
    """Compute Bland-Altman bias and 95% limits of agreement (pred - true)."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.size == 0 or true_arr.shape != pred_arr.shape:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length")
    diff = pred_arr - true_arr
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return {
        "n": int(diff.size),
        "bias": round(bias, 3),
        "sd": round(sd, 3),
        "loa_lower": round(bias - 1.96 * sd, 3),
        "loa_upper": round(bias + 1.96 * sd, 3),
    }


def save_portion_diagnostic_plots(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    out_dir: str,
    prefix: str = "portion",
) -> Tuple[str, str]:
    """Generate predicted-vs-actual scatter plot and Bland-Altman plot."""
    import matplotlib.pyplot as plt

    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Scatter plot
    scatter_path = os.path.join(out_dir, f"{prefix}_scatter.png")
    fig, ax = plt.subplots(figsize=(6, 6))
    lim_max = float(max(np.max(true_arr), np.max(pred_arr)) * 1.05)
    ax.scatter(true_arr, pred_arr, alpha=0.7)
    ax.plot([0, lim_max], [0, lim_max], "k--", linewidth=1, label="y = x")
    ax.set_xlabel("True Cooked Grams (g)")
    ax.set_ylabel("Predicted Grams (g)")
    ax.set_title("Portion Estimation: Predicted vs. Actual")
    ax.legend()
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=180)
    plt.close(fig)

    # 2. Bland-Altman plot
    ba_path = os.path.join(out_dir, f"{prefix}_bland_altman.png")
    stats = compute_bland_altman_stats(true_arr, pred_arr)
    means = (true_arr + pred_arr) / 2.0
    diffs = pred_arr - true_arr
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(means, diffs, alpha=0.7)
    ax.axhline(stats["bias"], color="blue", linestyle="-", label=f"Bias: {stats['bias']:.1f}g")
    ax.axhline(stats["loa_upper"], color="red", linestyle="--", label=f"+1.96 SD: {stats['loa_upper']:.1f}g")
    ax.axhline(stats["loa_lower"], color="red", linestyle="--", label=f"-1.96 SD: {stats['loa_lower']:.1f}g")
    ax.set_xlabel("Mean of True and Predicted Grams (g)")
    ax.set_ylabel("Difference: Predicted - True (g)")
    ax.set_title("Bland-Altman Agreement Plot")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ba_path, dpi=180)
    plt.close(fig)

    return scatter_path, ba_path

