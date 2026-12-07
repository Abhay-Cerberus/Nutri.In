"""Stage 4 Geometry Layer: reference calibration, ellipse tilt correction, and volume->grams."""

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

from src.models.portion_prior import get_prior_grams
from src.nutrition.nutrition import load_recipes
from src.utils.dish_registry import load_dish_metadata

FIVE_RUPEE_COIN_DIAMETER_MM = 25.0

CATEGORY_SHAPE_FILL_FACTOR = {
    "flat": 1.0,
    "countable": 0.80,
    "mounded": 0.67,
    "pooled_gravy": 0.85,
    "liquid": 0.90,
    "mixed": 0.80,
}


def estimate_px_per_mm_from_coin(
    coin_diameter_px: float,
    coin_diameter_mm: float = FIVE_RUPEE_COIN_DIAMETER_MM,
) -> float:
    """Calibrate pixel scale from detected 25 mm reference coin diameter."""
    if coin_diameter_px <= 0 or coin_diameter_mm <= 0:
        raise ValueError("Coin dimensions must be positive")
    return float(coin_diameter_px / coin_diameter_mm)


def estimate_px_per_mm_from_plate(
    plate_major_axis_px: float,
    plate_diameter_mm: float = 250.0,
) -> float:
    """Fallback pixel-scale calibration from standard plate diameter."""
    if plate_major_axis_px <= 0 or plate_diameter_mm <= 0:
        raise ValueError("Plate dimensions must be positive")
    return float(plate_major_axis_px / plate_diameter_mm)


def fit_ellipse_tilt_factor(plate_mask: np.ndarray, max_tilt_factor: float = 2.5) -> float:
    """Estimate perspective foreshortening factor (major/minor axis) from a binary plate mask."""
    ys, xs = np.nonzero(plate_mask > 0)
    if len(xs) < 10:
        return 1.0
    coords = np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])
    cov = np.cov(coords, rowvar=False)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    ratio = float(math.sqrt(eigvals[-1] / eigvals[0]))
    return max(1.0, min(max_tilt_factor, ratio))


def grabcut_segment_food(
    image_rgb: np.ndarray,
    rect: Optional[Tuple[int, int, int, int]] = None,
    iters: int = 5,
) -> np.ndarray:
    """Segment foreground food region using OpenCV GrabCut, or center-saliency fallback."""
    h, w = image_rgb.shape[:2]
    if rect is None:
        margin_x = max(1, int(round(w * 0.15)))
        margin_y = max(1, int(round(h * 0.15)))
        rect = (margin_x, margin_y, max(2, w - 2 * margin_x), max(2, h - 2 * margin_y))

    try:
        import cv2

        mask = np.zeros((h, w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
        return fg
    except ImportError:
        # Pure-NumPy fallback when opencv-python is absent: compare RGB distance from border median
        border = np.concatenate([
            image_rgb[0, :, :],
            image_rgb[-1, :, :],
            image_rgb[:, 0, :],
            image_rgb[:, -1, :],
        ], axis=0)
        bg_med = np.median(border, axis=0)
        dist = np.linalg.norm(image_rgb.astype(np.float32) - bg_med.astype(np.float32), axis=2)
        thresh = max(25.0, float(np.percentile(dist, 55)))
        mask = (dist > thresh).astype(np.uint8)
        x0, y0, bw, bh = rect
        box_mask = np.zeros((h, w), dtype=np.uint8)
        box_mask[y0:y0 + bh, x0:x0 + bw] = 1
        return (mask & box_mask).astype(np.uint8)


def estimate_grams_from_geometry(
    dish_id: str,
    food_mask: np.ndarray,
    px_per_mm: float,
    plate_mask: Optional[np.ndarray] = None,
    tilt_factor: Optional[float] = None,
    prior_grams: Optional[float] = None,
    clamp_pct: float = 0.40,
    metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    recipes: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Convert food mask area -> tilt-corrected cm^2 -> volume cm^3 -> grams, clamped to ±40% of prior."""
    if px_per_mm <= 0:
        raise ValueError("px_per_mm must be positive")

    meta_table = metadata or load_dish_metadata()
    if dish_id not in meta_table:
        raise ValueError(f"Unknown dish_id: {dish_id}")
    meta = meta_table[dish_id]

    if prior_grams is None:
        rec_table = recipes or load_recipes()
        prior_grams = get_prior_grams(rec_table[dish_id])

    resolved_tilt = (
        float(tilt_factor)
        if tilt_factor is not None
        else (fit_ellipse_tilt_factor(plate_mask) if plate_mask is not None else 1.0)
    )

    food_pixels = int(np.count_nonzero(food_mask > 0))
    px_per_cm = px_per_mm * 10.0
    area_cm2 = (food_pixels / (px_per_cm ** 2)) * resolved_tilt

    category = meta["portion_category"]
    fill_factor = CATEGORY_SHAPE_FILL_FACTOR.get(category, 0.80)
    height_cm = meta["height_prior_cm"]
    density = meta["density_g_per_cm3"]

    volume_cm3 = area_cm2 * height_cm * fill_factor
    unclamped_grams = volume_cm3 * density

    low_bound = prior_grams * (1.0 - clamp_pct)
    high_bound = prior_grams * (1.0 + clamp_pct)
    clamped_grams = max(low_bound, min(high_bound, unclamped_grams))

    return {
        "dish_id": dish_id,
        "portion_category": category,
        "food_pixels": food_pixels,
        "px_per_mm": round(px_per_mm, 4),
        "tilt_factor": round(resolved_tilt, 3),
        "area_cm2": round(area_cm2, 2),
        "volume_cm3": round(volume_cm3, 2),
        "unclamped_grams": round(unclamped_grams, 1),
        "prior_grams": round(prior_grams, 1),
        "clamp_bounds_g": (round(low_bound, 1), round(high_bound, 1)),
        "was_clamped": not (low_bound <= unclamped_grams <= high_bound),
        "predicted_grams": round(clamped_grams, 1),
        "density_status": meta["density_status"],
    }

