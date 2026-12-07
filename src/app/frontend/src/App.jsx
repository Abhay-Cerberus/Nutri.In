import React, { useEffect, useMemo, useState } from "react";
import {
  estimateKnownDish,
  fetchDishes,
  fetchHealth,
  predictPlate,
  refineEstimate,
} from "./api";
import {
  computeMacroEnergyShares,
  formatRange,
  formatServingUnitLabel,
} from "./formatters";

const QUICK_REFINEMENTS = [
  "smaller portion",
  "larger serving",
  "less oil",
  "extra ghee",
];

export default function App() {
  const [health, setHealth] = useState(null);
  const [dishes, setDishes] = useState([]);
  const [mode, setMode] = useState("photo"); // "photo" | "manual"

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [dishOverride, setDishOverride] = useState("");
  const [useGeometry, setUseGeometry] = useState(true);

  const [manualDishId, setManualDishId] = useState("palak_paneer");
  const [manualUnit, setManualUnit] = useState("");
  const [manualGrams, setManualGrams] = useState("");

  const [result, setResult] = useState(null);
  const [refineLog, setRefineLog] = useState(null);
  const [feedbackText, setFeedbackText] = useState("");

  const [loading, setLoading] = useState(false);
  const [refining, setRefining] = useState(false);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    let active = true;
    async function loadMeta() {
      try {
        const [h, d] = await Promise.all([fetchHealth(), fetchDishes()]);
        if (!active) return;
        setHealth(h);
        const list = d.dishes || [];
        setDishes(list);
        if (list.length > 0) {
          setManualDishId(list[0].dish_id);
          if (!h.classifier_loaded) {
            setDishOverride(list[0].dish_id);
          }
        }
      } catch (err) {
        if (active) {
          setErrorMsg(`Backend unreachable (${err.message}). Start uvicorn src.app.backend.main:app.`);
        }
      }
    }
    loadMeta();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const activeManualDish = useMemo(
    () => dishes.find((d) => d.dish_id === manualDishId) || null,
    [dishes, manualDishId]
  );

  function handleFileChange(event) {
    const file = event.target.files?.[0] || null;
    setSelectedFile(file);
    setErrorMsg("");
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setPreviewUrl(file ? URL.createObjectURL(file) : "");
  }

  async function runPhotoAnalysis(overrideId = dishOverride) {
    if (!selectedFile) {
      setErrorMsg("Select a dish photo first.");
      return;
    }
    setLoading(true);
    setErrorMsg("");
    setRefineLog(null);
    try {
      const data = await predictPlate({
        file: selectedFile,
        dishIdOverride: overrideId,
        useGeometry,
      });
      setResult(data);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function runManualEstimate(event) {
    event.preventDefault();
    setLoading(true);
    setErrorMsg("");
    setRefineLog(null);
    try {
      const data = await estimateKnownDish({
        dishId: manualDishId,
        grams: manualGrams !== "" ? Number(manualGrams) : null,
        unit: manualGrams === "" ? manualUnit || null : null,
      });
      const grams = data.estimated_grams ?? data.predicted_grams ?? data.nutrition?.cooked_grams;
      setResult({
        dish_id: manualDishId,
        estimated_grams: grams,
        prior_grams: data.predicted_grams ?? null,
        recognition: null,
        geometry: null,
        nutrition: data.nutrition,
      });
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleRefine(feedback) {
    const text = (feedback ?? feedbackText).trim();
    if (!result || !text) return;
    setRefining(true);
    setErrorMsg("");
    try {
      const refined = await refineEstimate({
        dishId: result.dish_id,
        currentGrams: result.estimated_grams,
        userFeedback: text,
      });
      setResult((prev) => ({
        ...prev,
        estimated_grams: refined.refined_grams,
        nutrition: refined.nutrition,
      }));
      setRefineLog(refined);
      setFeedbackText("");
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setRefining(false);
    }
  }

  const dishNameById = useMemo(
    () => Object.fromEntries(dishes.map((d) => [d.dish_id, d.dish_name])),
    [dishes]
  );
  const topConfidence =
    result?.recognition?.confidence ??
    result?.recognition?.top_k?.[0]?.probability ??
    0;
  const nutrition = result?.nutrition || null;
  const macroShares = computeMacroEnergyShares(nutrition);

  return (
    <main className="page-shell">
      <header className="hero-bar">
        <div>
          <h1>Nutri.In Plate Analyzer</h1>
          <p className="subtitle">
            IFCT 2017 moisture-corrected Indian cooked nutrition with geometry fusion and ±30% bounded refinement
          </p>
        </div>
        <div className="status-pills">
          <span className={`pill ${health ? "ok" : "warn"}`}>
            {health
              ? `API Online · ${health.dishes_loaded} dishes · ${health.ifct_rows} IFCT rows`
              : "Connecting to API…"}
          </span>
          {health && (
            <span className={`pill ${health.classifier_loaded ? "ok" : "warn"}`}>
              {health.classifier_loaded
                ? "Classifier checkpoint loaded"
                : "Manual dish selector active (no classifier ckpt)"}
            </span>
          )}
        </div>
      </header>

      {errorMsg && <div className="alert error">{errorMsg}</div>}

      <div className="grid-layout">
        <section className="card">
          <h2>1. Meal Input</h2>

          <div className="mode-tabs">
            <button
              type="button"
              className={`mode-tab ${mode === "photo" ? "active" : ""}`}
              onClick={() => setMode("photo")}
            >
              Upload Plate Photo
            </button>
            <button
              type="button"
              className={`mode-tab ${mode === "manual" ? "active" : ""}`}
              onClick={() => setMode("manual")}
            >
              Dish / Serving Prior
            </button>
          </div>

          {mode === "photo" ? (
            <div>
              <label className="dropzone">
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={handleFileChange}
                />
                {previewUrl ? (
                  <img src={previewUrl} alt="Selected plate preview" />
                ) : (
                  <>
                    <strong>Choose a plate image</strong>
                    <span className="subtitle">Supports JPEG, PNG, WEBP overhead or 45° photos</span>
                  </>
                )}
              </label>

              <div className="field-group" style={{ marginTop: 14 }}>
                <label htmlFor="dishOverride">
                  Dish Identification {health?.classifier_loaded ? "(optional override)" : "(required until ckpt set)"}
                </label>
                <select
                  id="dishOverride"
                  value={dishOverride}
                  onChange={(e) => setDishOverride(e.target.value)}
                >
                  {health?.classifier_loaded && <option value="">Auto-detect from photo</option>}
                  {dishes.map((d) => (
                    <option key={d.dish_id} value={d.dish_id}>
                      {d.dish_name} ({d.portion_category})
                    </option>
                  ))}
                </select>
              </div>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={useGeometry}
                  onChange={(e) => setUseGeometry(e.target.checked)}
                />
                Use GrabCut segmentation + height-prior geometry fusion
              </label>

              <button
                type="button"
                className="primary-btn"
                disabled={loading || !selectedFile}
                onClick={() => runPhotoAnalysis()}
              >
                {loading ? "Analyzing plate…" : "Analyze Photo Nutrition"}
              </button>
            </div>
          ) : (
            <form onSubmit={runManualEstimate}>
              <div className="field-group">
                <label htmlFor="manualDish">Frozen Scope Dish (30 classes)</label>
                <select
                  id="manualDish"
                  value={manualDishId}
                  onChange={(e) => {
                    setManualDishId(e.target.value);
                    setManualUnit("");
                  }}
                >
                  {dishes.map((d) => (
                    <option key={d.dish_id} value={d.dish_id}>
                      {d.dish_name} ({d.portion_category})
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label htmlFor="manualUnit">Standard Serving Unit (optional)</label>
                <select
                  id="manualUnit"
                  value={manualUnit}
                  onChange={(e) => setManualUnit(e.target.value)}
                  disabled={manualGrams !== ""}
                >
                  <option value="">Default dish median prior</option>
                  {Object.entries(activeManualDish?.serving_units || {}).map(([key, g]) => (
                    <option key={key} value={key}>
                      {formatServingUnitLabel(key, g)}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field-group">
                <label htmlFor="manualGrams">Or Exact Cooked Weight (grams)</label>
                <input
                  id="manualGrams"
                  type="number"
                  min="1"
                  step="0.5"
                  placeholder="Leave blank to use serving prior"
                  value={manualGrams}
                  onChange={(e) => setManualGrams(e.target.value)}
                />
              </div>

              <button type="submit" className="primary-btn" disabled={loading || !dishes.length}>
                {loading ? "Computing…" : "Compute IFCT Nutrition"}
              </button>
            </form>
          )}
        </section>

        <section className="card">
          <h2>2. Portion, Nutrition &amp; Refinement</h2>

          {!nutrition ? (
            <div className="empty-state">
              Upload a plate photo or pick a dish from the 30-dish registry to view calibrated cooked nutrition and uncertainty bounds.
            </div>
          ) : (
            <>
              {result.recognition?.needs_user_confirmation && (
                <div className="alert warn">
                  <strong>
                    Low classifier confidence ({(topConfidence * 100).toFixed(0)}%).
                  </strong>{" "}
                  Confirm the intended dish:
                  <div className="topk-chips">
                    {(result.recognition.top_k || []).map((cand) => (
                      <button
                        key={cand.dish_id}
                        type="button"
                        className="secondary-btn"
                        onClick={() => {
                          setDishOverride(cand.dish_id);
                          runPhotoAnalysis(cand.dish_id);
                        }}
                      >
                        {dishNameById[cand.dish_id] || cand.dish_id} ({(cand.probability * 100).toFixed(0)}%)
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <strong>{nutrition.dish_name}</strong>{" "}
                <span className="pill">{nutrition.confidence} recipe confidence</span>
              </div>

              <div className="headline-stats">
                <div className="stat-tile">
                  <div className="label">Estimated Calories</div>
                  <div className="value">{nutrition.kcal} kcal</div>
                  <div className="range-note">
                    Uncertainty range: {formatRange(nutrition.kcal_range, "kcal")}
                  </div>
                </div>
                <div className="stat-tile">
                  <div className="label">Cooked Portion</div>
                  <div className="value">{result.estimated_grams} g</div>
                  <div className="range-note">
                    Range: {formatRange(nutrition.grams_range, "g")}
                  </div>
                </div>
              </div>

              <div className="macro-grid">
                <div className="macro-box">
                  <span>Protein</span>
                  <strong>{nutrition.protein_g} g</strong>
                  <small>{macroShares.proteinPct}% kcal</small>
                </div>
                <div className="macro-box">
                  <span>Carbs</span>
                  <strong>{nutrition.carbs_g} g</strong>
                  <small>{macroShares.carbsPct}% kcal</small>
                </div>
                <div className="macro-box">
                  <span>Fat</span>
                  <strong>{nutrition.fat_g} g</strong>
                  <small>{macroShares.fatPct}% kcal</small>
                </div>
              </div>

              <div className="macro-bar" aria-label="Macro energy split">
                <div className="bar-protein" style={{ width: `${macroShares.proteinPct}%` }} />
                <div className="bar-carbs" style={{ width: `${macroShares.carbsPct}%` }} />
                <div className="bar-fat" style={{ width: `${macroShares.fatPct}%` }} />
              </div>

              <div className="meta-box">
                <div>
                  <strong>Per 100g cooked:</strong> {nutrition.kcal_per100g_cooked} kcal ·{" "}
                  P {nutrition.protein_per100g_cooked}g · C {nutrition.carbs_per100g_cooked}g ·{" "}
                  F {nutrition.fat_per100g_cooked}g
                </div>
                <div>
                  <strong>Recipe source:</strong> {nutrition.source}
                </div>
                {result.geometry && (
                  <div>
                    <strong>Portion trace:</strong> prior {result.prior_grams}g → geometry{" "}
                    {result.geometry.predicted_grams}g (clamp{" "}
                    {formatRange(result.geometry.clamp_bounds_g, "g")})
                  </div>
                )}
              </div>

              <div className="refiner-section">
                <div className="field-group">
                  <label htmlFor="refineInput">3. Chat Refiner (strictly bounded ±30%)</label>
                  <div className="quick-pills">
                    {QUICK_REFINEMENTS.map((label) => (
                      <button
                        key={label}
                        type="button"
                        className="secondary-btn"
                        disabled={refining}
                        onClick={() => handleRefine(label)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <form
                    className="refine-form"
                    onSubmit={(e) => {
                      e.preventDefault();
                      handleRefine();
                    }}
                  >
                    <input
                      id="refineInput"
                      type="text"
                      placeholder='e.g. "half portion", "less oil", "+20%"'
                      value={feedbackText}
                      onChange={(e) => setFeedbackText(e.target.value)}
                    />
                    <button type="submit" disabled={refining || !feedbackText.trim()}>
                      {refining ? "Applying…" : "Refine"}
                    </button>
                  </form>
                </div>

                {refineLog && (
                  <div className="refine-note">
                    <strong>
                      {refineLog.previous_grams}g ({refineLog.previous_kcal} kcal) →{" "}
                      {refineLog.refined_grams}g ({refineLog.refined_kcal} kcal)
                    </strong>{" "}
                    · Factor {refineLog.refinement.adjustment_factor}×
                    {refineLog.refinement.was_clamped ? " (clamped to [0.70, 1.30])" : ""}
                    <div>{refineLog.refinement.reasoning}</div>
                  </div>
                )}
              </div>
            </>
          )}
        </section>
      </div>
    </main>
  );
}
