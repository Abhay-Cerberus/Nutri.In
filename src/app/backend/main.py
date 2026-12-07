"""FastAPI backend integrating Stage 3 recognition, Stage 4 portion estimation, Stage 1 nutrition, and Stage 5 constrained refiner."""

import os
import tempfile
from functools import lru_cache
from typing import Any, Dict, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.benchmark.refiner import apply_constrained_refinement
from src.models.dataset import load_rgb_image
from src.models.portion_fusion import fuse_portion_estimates
from src.models.portion_prior import get_prior_grams, predict_prior_only
from src.nutrition.nutrition import compute_nutrition, load_ifct, load_recipes
from src.segmentation.geometry import (
    estimate_grams_from_geometry,
    estimate_px_per_mm_from_plate,
    grabcut_segment_food,
)
from src.utils.dish_registry import load_dish_metadata

app = FastAPI(title="Nutri.In API", version="0.1.0")

_DEFAULT_CORS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"]
_cors_env = os.environ.get("NUTRI_CORS_ORIGINS", "")
_cors_origins = [o.strip() for o in _cors_env.split(",") if o.strip()] or _DEFAULT_CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def _cached_recipes() -> Dict[str, Any]:
    return load_recipes()


@lru_cache(maxsize=1)
def _cached_ifct() -> Dict[str, Any]:
    return load_ifct()


@lru_cache(maxsize=1)
def _cached_metadata() -> Dict[str, Any]:
    return load_dish_metadata()


@lru_cache(maxsize=1)
def _cached_predictor():
    ckpt = os.environ.get("NUTRI_CLASSIFIER_CKPT")
    if not ckpt or not os.path.isfile(ckpt):
        return None
    from src.models.predictor import DishPredictor

    return DishPredictor(ckpt)


class EstimateRequest(BaseModel):
    dish_id: str
    grams: Optional[float] = Field(default=None, gt=0)
    unit: Optional[str] = None
    uncertainty_pct: float = Field(default=25.0, ge=0.0, le=100.0)


class RefineRequest(BaseModel):
    dish_id: str
    current_grams: float = Field(gt=0)
    user_feedback: str = ""
    adjustment_factor: Optional[float] = None
    uncertainty_pct: float = Field(default=25.0, ge=0.0, le=100.0)


@app.get("/health")
def health() -> Dict[str, Any]:
    """Service liveness and loaded asset status."""
    return {
        "status": "ok",
        "dishes_loaded": len(_cached_recipes()),
        "ifct_rows": len(_cached_ifct()),
        "classifier_loaded": _cached_predictor() is not None,
    }


@app.get("/dishes")
def list_dishes() -> Dict[str, Any]:
    """List the 30 frozen dishes, portion categories, and serving units."""
    recipes = _cached_recipes()
    metadata = _cached_metadata()
    items = []
    for dish_id, dish in recipes.items():
        meta = metadata.get(dish_id, {})
        items.append({
            "dish_id": dish_id,
            "dish_name": dish["dish_name"],
            "portion_category": meta.get("portion_category", "unknown"),
            "serving_units": dish.get("serving_units", {}),
            "confidence": dish.get("confidence", "unknown"),
        })
    return {"count": len(items), "dishes": items}


@app.post("/estimate")
def estimate_from_dish(req: EstimateRequest) -> Dict[str, Any]:
    """Compute nutrition from a known dish_id and either explicit grams or a serving-unit prior."""
    recipes = _cached_recipes()
    ifct = _cached_ifct()
    if req.dish_id not in recipes:
        raise HTTPException(status_code=404, detail=f"Unknown dish_id: {req.dish_id}")

    try:
        if req.grams is not None:
            nutrition = compute_nutrition(
                req.dish_id, req.grams, recipes=recipes, uncertainty_pct=req.uncertainty_pct, ifct=ifct
            )
            return {"mode": "explicit_grams", "estimated_grams": req.grams, "nutrition": nutrition}
        return {"mode": "prior_only", **predict_prior_only(req.dish_id, recipes=recipes, ifct=ifct, unit=req.unit, uncertainty_pct=req.uncertainty_pct)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def run_plate_prediction(
    image_path: str,
    dish_id_override: Optional[str] = None,
    use_geometry: bool = True,
) -> Dict[str, Any]:
    """Run recognition (or override), geometry + prior portion estimation, and IFCT nutrition."""
    recipes = _cached_recipes()
    ifct = _cached_ifct()
    metadata = _cached_metadata()
    predictor = _cached_predictor()

    recognition: Optional[Dict[str, Any]] = None
    if dish_id_override:
        if dish_id_override not in recipes:
            raise HTTPException(status_code=404, detail=f"Unknown dish_id_override: {dish_id_override}")
        chosen_dish = dish_id_override
    elif predictor is not None:
        recognition = predictor.predict(image_path)
        chosen_dish = recognition["top1_dish_id"]
    else:
        raise HTTPException(
            status_code=400,
            detail="No classifier checkpoint configured (NUTRI_CLASSIFIER_CKPT) and no dish_id_override provided.",
        )

    prior_g = get_prior_grams(recipes[chosen_dish])
    geo_res: Optional[Dict[str, Any]] = None
    if use_geometry:
        rgb = np.asarray(load_rgb_image(image_path), dtype=np.uint8)
        food_mask = grabcut_segment_food(rgb)
        # Assume standard 250mm plate spans ~80% of min image dimension when coin detector is not provided
        px_per_mm = estimate_px_per_mm_from_plate(min(rgb.shape[0], rgb.shape[1]) * 0.80)
        geo_res = estimate_grams_from_geometry(
            chosen_dish, food_mask, px_per_mm=px_per_mm, prior_grams=prior_g, metadata=metadata, recipes=recipes
        )
        fused_g = round(fuse_portion_estimates(prior_g, geometry_g=geo_res["predicted_grams"], regression_g=None), 1)
    else:
        fused_g = round(prior_g, 1)

    nutrition = compute_nutrition(chosen_dish, fused_g, recipes=recipes, ifct=ifct)
    return {
        "dish_id": chosen_dish,
        "recognition": recognition,
        "prior_grams": round(prior_g, 1),
        "geometry": geo_res,
        "estimated_grams": fused_g,
        "nutrition": nutrition,
    }


@app.post("/predict")
async def predict_from_photo(
    file: UploadFile = File(...),
    dish_id_override: Optional[str] = Form(default=None),
    use_geometry: bool = Form(default=True),
) -> Dict[str, Any]:
    """Upload a meal image and run the integrated Nutri.In pipeline."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".img") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        return run_plate_prediction(tmp_path, dish_id_override=dish_id_override, use_geometry=use_geometry)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/refine")
def refine_estimate(req: RefineRequest) -> Dict[str, Any]:
    """Apply constrained ±30% refinement to an existing portion estimate."""
    recipes = _cached_recipes()
    ifct = _cached_ifct()
    if req.dish_id not in recipes:
        raise HTTPException(status_code=404, detail=f"Unknown dish_id: {req.dish_id}")

    llm_suggestion = (
        {"adjustment_factor": req.adjustment_factor, "adjustment_type": "api_override"}
        if req.adjustment_factor is not None
        else None
    )
    return apply_constrained_refinement(
        dish_id=req.dish_id,
        current_grams=req.current_grams,
        user_feedback=req.user_feedback,
        llm_suggestion=llm_suggestion,
        recipes=recipes,
        ifct=ifct,
        uncertainty_pct=req.uncertainty_pct,
    )


_FRONTEND_DIST = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")
)
if os.path.isdir(_FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="frontend")
