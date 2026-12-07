# Nutri.In: Grounded Cooked-Indian-Food Calorie Estimation from Monocular Plate Images with Empirical Uncertainty Bounds

> **Status:** Stage 6 IMRaD Living Draft (`v0`). Audited Stage 1 nutrition tables, Stage 2 exploratory web-photo QA, and Stage 3 dataset statistics reflect measured repository outputs as of `2026-12-06`. Downstream GPU training, kitchen-scale held-out plate evaluations, and multimodal LLM API runs remain marked `[PENDING]`.

---

## Abstract

General-purpose Vision-Language Models (VLMs) and Western nutrition calculators suffer systematic errors on cooked Indian meals due to regional dish nomenclature, unmodeled hydration changes between raw and cooked weights, absorbed cooking fats, and absent reference rows in Western Food Composition Tables (FCTs). We present **Nutri.In**, a transparent pipeline combining: (1) a 30-dish Indian cooked recipe database anchored to **IFCT 2017** raw ingredient entries with **Chiplonkar moisture-retention scaling**, validated against the Indian Nutrient Databank (INDB 2024); (2) a dish classifier trained on a cleaned subset of the Khana Indian food dataset with low-confidence Top-3 disambiguation; (3) monocular portion estimation fusing serving priors, segmentation-derived projected geometry with category height priors, and an image-based Huber-loss regressor clamped within `±40%` of dish priors; and (4) an optional **±30% constrained feedback refiner** that prevents conversational hallucinations while communicating empirical category uncertainty bounds. Across 28 INDB-matched dishes, 18 fall within `±25%` of INDB cooked energy density with documented culinary explanations for the remaining 10 (`stage1_sanity_check_report.md`). Held-out kitchen-scale benchmark comparisons against zero-shot GPT-4o and Gemini Flash (`[PENDING]`) are fully automated via `run_benchmark.py`.

---

## 1. Introduction

1. **Clinical & Consumer Motivation:** Dietary logging tools routinely rely on Western databases (USDA FoodData Central) or uncalibrated black-box VLM guesses that fail on thali bowls, flatbreads, and fat-rich Indian gravies.
2. **Core Technical Challenges in Indian Food Computer Vision:**
   - High intra-class visual ambiguity (e.g., gravies vs dals) and non-standard plate geometry.
   - Raw-to-cooked yield shifts (rice/legumes absorb 2–3× water; fried snacks lose moisture and absorb oil).
   - Lack of a unified benchmark comparing grounded CV-plus-FCT pipelines against zero-shot multimodal LLMs on weighed Indian plates.
3. **Contributions:**
   - **C1 (Grounded Nutrition Layer):** Sourced 30-dish recipe manual backed by `52` IFCT 2017 Table 1 rows and `15` UK CoFID/USDA auxiliary rows (`src/nutrition/`), cross-checked against INDB 2024.
   - **C2 (Hybrid Recognition & Bounded Monocular Portion Fusion):** Extensionless-image-safe Khana pipeline (`src/models/`) plus `±40%`-clamped geometry-height-prior fusion and validation-quantile uncertainty intervals (`src/segmentation/`, `src/models/portion_fusion.py`).
   - **C3 (Controlled VLM/LLM Benchmark & Constrained Refiner):** Pre-registered dual prompts (`benchmark/PROMPTS.md`), resilient JSON/regex parser, and strictly `[0.70, 1.30]`-bounded conversational refiner (`src/benchmark/refiner.py`).

---

## 2. Related Work

See [RELATED_WORK_DRAFT_v0.md](file:///a:/Study/Projects/Nutri.In/docs/papers/RELATED_WORK_DRAFT_v0.md) and [ANNOTATED_BIBLIOGRAPHY.md](file:///a:/Study/Projects/Nutri.In/docs/papers/ANNOTATED_BIBLIOGRAPHY.md) for full literature synthesis across four pillars:
- **§2.1 Indian Food Image Datasets:** Khana (80 classes) vs Western Food-101 / Nutrition5k.
- **§2.2 Food Composition & Cooked Nutrient Modeling:** IFCT 2017, INDB 2024 (Vijayakumar et al.), and Chiplonkar & Agte (2007) moisture-retention recipe scaling.
- **§2.3 Monocular Portion Size Estimation:** Pixel-to-mm coin/plate calibration, DeepLabV3/U-Net segmentation, tilt correction, and monocular height priors.
- **§2.4 Multimodal LLMs & Interactive Refinement:** Zero-shot GPT-4V / Gemini evaluation gaps and guardrails against unconstrained conversational multiplier drift.

---

## 3. Methodology

### 3.1 Scope, Recipe Sourcing & Moisture-Corrected FCT Lookup
- **Frozen 30-Dish Scope:** Defined in `SCOPE.md` across 6 shape/portion categories (`flat`, `countable`, `mounded`, `pooled_gravy`, `liquid`, `mixed`).
- **Cooked Nutrient Formula:** For each recipe with raw ingredient masses $r_i$, nutrient per 100g values $c_i$ from IFCT/CoFID/USDA, and measured total cooked yield $M_{\text{cooked}}$ (`cooked_total_g`):
  $$\text{Nutrient}_{100\text{g cooked}} = \frac{100}{M_{\text{cooked}}} \sum_i \frac{r_i}{100} c_i$$
- **Uncertainty Band:** Baseline `±25%` expanded empirically per portion category from held-out validation absolute percentage error quantiles (`compute_category_uncertainty_pct`).

### 3.2 Real Dataset Curation & Hygiene
- **Khana Classification Dataset (`data/raw/khana/`):** Audited `131,819` valid RGB-decodable images across 80 classes (`79,410` images across the 30 target dishes; `0` corrupt files). Audit filtered `16,253` macOS `.DS_Store` / `._*` artifacts, handled universal extensionless image filenames via PIL content decoding (`load_rgb_image`), and addressed `29.53×` target imbalance (`267` `amritsari_kulcha` vs `7,884` `paneer_masala`) using inverse-frequency loss weights capped at `5.0`.
- **Exploratory Web Collection (`web_estimated`):** `412` web recipe images passed visual integrity checks (`0` missing, `0` corrupt, `0` blurry at Laplacian variance `< 50`, `1` Hamming-0 near-duplicate), but carry only `7` coarse category defaults (`weight_status = estimated_not_measured`) and cover only `21` exact/alias matches across `18/30` frozen dishes. Per data hygiene rules, they are excluded from kitchen-scale training and evaluation and used solely for cross-source dish recognition testing (`n=21`).
- **Kitchen-Scale Benchmark Collection:** `PHOTO_COLLECTION_PROTOCOL.md` defines digital scale weighing (`±1g`), overhead and `45°` views, and `25.0 mm` ₹5 coin reference calibration (`[PENDING physical collection]`).

### 3.3 Hybrid Pipeline Architecture
1. **Recognition:** ResNet-50 baseline, ConvNeXt-Small (`convnext_small.fb_in22k_ft_in1k`), and MobileNetV3-Large (`mobilenetv3_large_100`) (`224×224`, AdamW `3e-4` / `3e-5`, cosine decay, `fp16` AMP, up to `15` epochs). Low-confidence plates (`top1_prob < 0.70`) trigger interactive Top-3 user selection in the web UI.
2. **Segmentation & Projected Geometry:** Zero-training GrabCut baseline vs fine-tuned DeepLabV3-MobileNetV3 / U-Net evaluated via binary IoU/Dice; plate ellipse semi-axis tilt correction (`tilt_factor = max_axis / min_axis`); projected volume-to-gram conversion clamped within `[0.60 × prior, 1.40 × prior]`.
3. **Portion Fusion:** Weighted combination $w_p P_{\text{prior}} + w_g P_{\text{geo}} + w_r P_{\text{reg}}$ tuned over the `66`-point simplex grid (`step=0.1`).

### 3.4 LLM Benchmark & Constrained Refiner
- **Pre-registered Prompts (`benchmark/PROMPTS.md`):** Variant A (strict JSON schema + unit constraints) and Variant B (free-text baseline).
- **Constrained Refiner:** Maps natural-language user cues (`"half portion"`, `"less oil"`, explicit `%` changes) to a portion multiplier strictly clamped to `[0.70, 1.30]` (`±30%`) before recomputing IFCT nutrients.

---

## 4. Experiments & Results

### 4.1 Stage 1: Recipe Database & INDB 2024 Sanity Check *(Completed)*
- **Coverage:** `52` IFCT 2017 Table 1 rows, `15` CoFID/USDA rows, `30/30` manual-sourced recipes (`0` ad-hoc nutrition overrides).
- **Comparison (`stage1_sanity_check_report.md`):** `28/30` dishes matched directly against INDB 2024 cooked values (`amritsari_kulcha` and `vada_pav` have no direct single-dish INDB match). `18/28` agreed within `±25%`. The `10/28` flagged (`> ±25%`) discrepancies (`palak_paneer +88.2%`, `dal_khichdi +27.5%`, `chapati +51.5%`, `chole_bhature -72.9%`, `puri_bhaji -78.1%`, `medu_vada -55.2%`, `pav_bhaji +69.3%`, `onion_pakoda -49.6%`, `seekh_kebab +85.7%`, `hara_bhara_kabab -57.6%`) trace to Chiplonkar cooked hydration yields, oil/ghee enrichment, and combo-plate vs dry single-item INDB reference definitions.

### 4.2 Stage 3: Classification Backbone Comparison *(MobileNetV3 Complete; ResNet-50 / ConvNeXt-Small Pending)*
Evaluated on `khana_30_test.csv` (`n=7936` held-out images) and benchmarked at `batch=1` (`50` runs, `10` warmup) on an `8`-thread Windows CPU and `RTX 5050 Laptop GPU` (`stage3_eval.json`, [stage3_confusion_matrix.png](file:///a:/Study/Projects/Nutri.In/docs/figures/stage3_confusion_matrix.png)):

| Model | Khana Top-1 (%) | Khana Top-3 (%) | Macro Acc (%) | Params (M) | Latency CPU / GPU (ms) |
|---|---:|---:|---:|---:|---:|
| MobileNetV3-Large (`6` epochs) | `88.04%` | `96.51%` | `88.57%` | `4.24` | `12.73` / `6.58` |
| ResNet-50 (`15` epochs) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| ConvNeXt-Small (`15` epochs) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

- **Per-Class Spread (`MobileNetV3-Large`):** `30/30` classes achieved `>= 70%` Top-1 accuracy (strongest: `onion_pakoda` `100.0%`, `chole_bhature` `95.76%`, `hara_bhara_kabab` `95.68%`, `palak_paneer` `95.27%`; most confusable gravies: `fish_curry` `76.13%`, `paneer_masala` `76.90%`, `aloo_gobi` `79.21%`).
- **Cross-Source Domain Shift (`web_estimated`, `n=21` Tarla Dalal dishes):** Top-1 dropped `-7.09 pp` (`88.04% -> 80.95%`), while Top-3 remained **`100.00%`** (`21/21`) and `<70%` low-confidence flagging caught `2/21` ambiguous dishes (`chole_bhature`, `pav_bhaji`). Stage 2 phone-photo domain shift awaits physical collection.

### 4.3 Stage 4: Portion Estimation Ablation *(Pending Scale Dataset)*
| Variant | Portion MAE (g) | Calorie MAE (kcal) | % within ±20% |
|---|---:|---:|---:|
| Prior only | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Prior + geometry | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Prior + regression | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Full fusion (prior+geo+reg) | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 4.4 Stage 5: Nutri.In vs Zero-Shot Multimodal LLMs *(Pending Scale Dataset & API Runs)*
| System | Parsed | Calorie MAE (kcal) | MAPE (%) | RMSE (kcal) | % within ±20% | Portion MAE (g) |
|---|---|---:|---:|---:|---:|---:|
| Serving-Prior Baseline | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| GPT-4o (Variant A) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Gemini Flash (Variant A) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |
| Nutri.In (Full Pipeline) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` |

### 4.5 Stage 5: Constrained vs Unconstrained Refiner Stress Test *(Synthetic Stress Evaluation)*
Across `8` deterministic adversarial portion/preparation feedback test cases (`data/processed/refiner_experiment_summary.md`, `synthetic_stress_cases` mode, `100.0%` clamp activation within `[0.70, 1.30]`):

| Variant | Portion MAE (g) | Calorie MAE (kcal) | Max Calorie Error (kcal) | % within ±20% |
|---|---:|---:|---:|---:|
| Initial estimate (no refiner) | 36.25 | 65.31 | 91.6 | 50.0% |
| Unconstrained refiner | 75.56 | 131.48 | 277.1 | 0.0% |
| Constrained refiner (`[0.70, 1.30]`) | 18.88 | 33.49 | 58.4 | 100.0% |

*Real weighed-photo refiner evaluation (`30` held-out plates): `[PENDING]`.*

---

## 5. Discussion, Limitations & Safety

- **Single-Plate View:** Stacked items and submerged solid-to-liquid ratios (e.g., paneer cubes in thick gravy) cannot be resolved reliably from monocular views alone.
- **Hidden Oil Absorption:** Because home vs restaurant oil/ghee quantities vary substantially, point calorie predictions remain accompanied by explicit uncertainty intervals (`kcal_range`).
- **Clinical Disclaimer:** Nutri.In is a research dietary-awareness prototype (`±25%` nominal error envelope) and must not be used for medical insulin dosing or clinical nutrition management.

---

## 6. Conclusion & Reproducibility

All deterministic nutrition calculations, Khana dataset preparation, Stage 4/5 evaluation metrics, FastAPI + React web prototype, and automated unit checks are runnable from repository root via `python run_benchmark.py` and `python -m unittest discover -s tests -v`.
