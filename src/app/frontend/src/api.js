const API_BASE = (import.meta?.env?.VITE_API_BASE || "").replace(/\/$/, "");

function apiUrl(path) {
  return `${API_BASE}${path}`;
}

async function parseJsonOrThrow(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `Request failed with status ${response.status}`);
  }
  return data;
}

export async function fetchHealth() {
  const res = await fetch(apiUrl("/health"));
  return parseJsonOrThrow(res);
}

export async function fetchDishes() {
  const res = await fetch(apiUrl("/dishes"));
  return parseJsonOrThrow(res);
}

export async function predictPlate({ file, dishIdOverride = "", useGeometry = true }) {
  const form = new FormData();
  form.append("file", file);
  if (dishIdOverride) {
    form.append("dish_id_override", dishIdOverride);
  }
  form.append("use_geometry", String(Boolean(useGeometry)));

  const res = await fetch(apiUrl("/predict"), {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow(res);
}

export async function estimateKnownDish({ dishId, grams = null, unit = null, uncertaintyPct = 25.0 }) {
  const payload = {
    dish_id: dishId,
    uncertainty_pct: uncertaintyPct,
  };
  if (grams !== null && grams !== "") {
    payload.grams = Number(grams);
  } else if (unit) {
    payload.unit = unit;
  }

  const res = await fetch(apiUrl("/estimate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res);
}

export async function refineEstimate({ dishId, currentGrams, userFeedback, adjustmentFactor = null, uncertaintyPct = 25.0 }) {
  const payload = {
    dish_id: dishId,
    current_grams: Number(currentGrams),
    user_feedback: userFeedback || "",
    uncertainty_pct: uncertaintyPct,
  };
  if (adjustmentFactor !== null && adjustmentFactor !== undefined) {
    payload.adjustment_factor = Number(adjustmentFactor);
  }

  const res = await fetch(apiUrl("/refine"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonOrThrow(res);
}
