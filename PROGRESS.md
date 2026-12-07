# 📊 Nutri.In — Progress Tracker

> **Last updated:** 2026-12-08
> **Current Phase:** Stage 1 Done; Stage 3 MobileNetV3 Trained & Evaluated (`88.04%` Top-1, `96.51%` Top-3); Frontend Built & Served by FastAPI; Stage 2 Scale Photos, Stage 4/5 Benchmarks & Heavier Backbones Remaining

---

## ✅ Week 0 — Pre-Project Checklist

### Automated Setup (Done by code)

| # | Task | Status | Notes |
|---|------|--------|-------|
| 1 | GitHub repo created with folder structure | ✅ Done | Git initialized, full directory tree created |
| 2 | `.gitignore` configured | ✅ Done | Python, data, weights, IDE, frontend patterns |
| 3 | `README.md` with project overview + repo map | ✅ Done | Covers claims, structure, setup, team roles |
| 4 | `SCOPE.md` template (IN/OUT + dish list table) | ✅ Done | Dish list table to be filled in Week 1 |
| 5 | `FINDINGS.md` experiment log template | ✅ Done | Same-day update rule documented |
| 6 | `requirements.txt` with all dependencies | ✅ Done | PyTorch, timm, DVC, W&B, FastAPI, OpenAI, etc. |
| 7 | `recipes/recipes.json` schema + example entry | ✅ Done | One example (Rajma Curry) showing full structure |
| 8 | `recipes/ifct_lookup.csv` template | ✅ Done | Header row + extraction instructions |
| 9 | `src/nutrition/nutrition.py` skeleton | ✅ Done | grams → kcal/P/C/F with uncertainty range |
| 10 | `tests/test_nutrition.py` unit tests | ✅ Done | 7 tests covering linearity, ranges, edge cases |
| 11 | `benchmark/PROMPTS.md` LLM prompt templates | ✅ Done | 2 variants + constrained refiner prompt |
| 12 | Python `__init__.py` files for all packages | ✅ Done | src/, nutrition/, models/, segmentation/, etc. |
| 13 | `.gitkeep` files for empty directories | ✅ Done | Ensures Git tracks empty folders |
| 14 | DVC initialized (`dvc init`) | ✅ Done | DVC initialized, initial commit made |

### Manual Tasks (Team must do)

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 15 | Weights & Biases account created | Done | All | Create shared W&B project for experiment tracking |
| 16 | Hardware decision finalized | Done | All | Colab Pro (~₹500/mo) vs Kaggle (30h free) vs Lab GPU |
| 17 | Budget items purchased | Done | Data Lead | Kitchen scale ₹300–500, consent forms ₹100, misc ₹200 |
| 18 | Shared Google Drive folder created | Done | Any | Folders: `papers/`, `meeting-notes/`, `dataset-docs/`, `figures/` |
| 19 | Team role assignments confirmed | Done | All | A=Data, B=Models, C=Systems |
| 20 | Guide checkpoint #1 — repo + scope email | Done | All | Show repo + scope confirmation to guide |
| 21 | Push repo to GitHub (remote) | Done | Any | Create GitHub repo and push initial commit |

---

## ✅ Week 1 — Stage 0: Literature & Scope Lock

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | Annotated bibliography (≥12 papers) | ✅ Done | All | 14 papers annotated in `docs/papers/ANNOTATED_BIBLIOGRAPHY.md` |
| 2 | Freeze dish list in `SCOPE.md` (30 dishes) | ✅ Done | Data Lead | 30 dishes selected: 8 curries, 4 rice/dal, 6 breads, 5 South Indian, 5 snacks, 2 kebabs |
| 3 | Download Khana labels + verify class overlap | ✅ Done | Models Lead | Labels (80 classes) + taxonomy saved to `data/raw/khana/`. All 30 dishes verified in Khana |
| 4 | Download IFCT 2017 → extract `ifct_lookup.csv` | ✅ Done | Systems Lead | Decoded IFCT PDF Table 1 (52 rows w/ PDF pages in `recipes/ifct_lookup.csv`) + 15 UK CoFID/USDA rows in `recipes/cofid_usda_lookup.csv` |
| 5 | Related work draft (~1.5 pages) | ✅ Done | All | `docs/papers/RELATED_WORK_DRAFT_v0.md` — covers recognition, portion est., LLM benchmarks |
| 6 | `SCOPE.md` committed with frozen dish list | ✅ Done | Data Lead | Frozen 2026-10-24. Includes portion difficulty ratings + height-prior categories |

---

## ✅ Weeks 2–3 — Stage 1: Nutrition Backbone

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | Recipe collection protocol documented | ✅ Done | Data Lead | `docs/dataset-docs/RECIPE_COLLECTION_PROTOCOL.md`; canteen weighing in Stage 2 upgrades confidence to `high` |
| 2 | Build `recipes.json` (≥25 dishes, sourced) | ✅ Done (`medium`) | Data Lead | All 30 dishes sourced from culinary manuals via INDB (`ASC`/`BFP`/`OSR`); 0 ad-hoc overrides; tagged `medium` until Stage 2 weighing (`high`) |
| 3 | Extract IFCT values → `ifct_lookup.csv` | ✅ Done | Systems Lead | 52 IFCT 2017 Table 1 rows transcribed from PDF + 15 verified CoFID/USDA rows (`recipes/cofid_usda_lookup.csv`) |
| 4 | Implement `nutrition.py` fully | ✅ Done | Systems Lead | Resolves IFCT + CoFID/USDA FCT codes, applies Chiplonkar moisture correction, uncertainty ranges, and strict validation |
| 5 | Sanity-check experiment | ✅ Done | Systems Lead | Compared 28/30 dishes vs `INDB 2024` (`recipes/reference_values.csv`): 18 within ±25%, 10 flagged & investigated in `data/processed/stage1_sanity_check_report.md` & `FINDINGS.md` |
| 6 | Replicate Chiplonkar's method (3 dishes) | ✅ Done | Data Lead | `src/nutrition/chiplonkar_method_demo.py` shows raw-sum vs moisture-corrected vs INDB comparison for `aloo_paratha`, `palak_paneer`, `dal_khichdi` |
| 7 | Unit tests pass with real data | ✅ Done | Systems Lead | 12 tests in `tests/test_nutrition.py` pass on verified IFCT/CoFID/USDA lookups, INDB-sourced recipes, and `reference_values.csv` |

---

## 📋 Weeks 3–5 — Stage 2: Weighed Photo Dataset

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | Collection protocol document written | ✅ Done | Data Lead | `docs/dataset-docs/PHOTO_COLLECTION_PROTOCOL.md` + `data/raw/weighed_photos/annotations_template.csv` |
| 2 | Collect ≥400 weighed photos | ❌ Scale Photos Needed (`web_estimated` exploratory only) | All | Audited `web_estimated` (412 images, `estimated_not_measured`, 0 missing/corrupt/blurry, 1 Hamming-0 dup, 21 exact matches / 18 dishes via `src/utils/audit_web_estimated.py`); unsuitable as scale ground truth (`web_estimated/README.md`). Physical scale photos still required |
| 3 | Master annotation CSV complete | ⚠️ Partial | Data Lead | Schema template + strict validator (`src/utils/dataset_qa.py`) built & tested; physical rows pending |
| 4 | Data split: Train 250 / Val 100 / Test 100 | ⚠️ Partial | Models Lead | Stratified splitter (`src/utils/split_weighed_photos.py`) built & tested with deficit-balanced allocation; awaits real photos |
| 5 | Test set checksum committed | ⚠️ Partial | Models Lead | SHA-256 manifest generator & tamper-verification (`--verify`) implemented & tested; awaits real test split |
| 6 | QA: blur detection + duplicate check | ✅ Tooling Done | Models Lead | Laplacian variance blur + SHA-256 + dHash duplicate QA implemented & tested in `src/utils/dataset_qa.py` |

---

## 📋 Weeks 5–7 — Stage 3: Dish Recognition

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 0 | Khana audit & stratified splits (`khana_30` + `khana_80`) | ✅ Done | Models Lead | Audited 131,819 valid images (79,410 in 30 classes), filtered 16,253 `.DS_Store`/`._*` files, built `data/splits/khana_*.csv`, `configs/khana_30_classes.json`, `docs/figures/khana_30_class_distribution.png` |
| 1 | ResNet-50 baseline on Khana | ⚠️ Code Ready | Models Lead | `src/models/train_classifier.py` + `configs/stage3_recognition.yaml` ready (`PyTorch 2.11+cu128` installed; ~30–60 min GPU run remaining) |
| 2 | ConvNeXt-Small training | ⚠️ Code Ready | Models Lead | Same pipeline (`--model convnext_small.fb_in22k_ft_in1k`) with class-weighted loss for 29.53x imbalance (~1–2 hr GPU run remaining) |
| 3 | MobileNetV3 training | ✅ Done (6 epochs) | Models Lead | Trained `mobilenetv3_large_100` (`4.24M` params) on `khana_30_train` (`weights/mobilenetv3_demo_best.pt`, **87.89%** val top-1, **98.65%** val top-5) |
| 4 | Domain-gap experiment | ⚠️ Web Done / Phone Pending | Models Lead | Cross-source `web_estimated` Tarla Dalal test (`n=21`): **80.95%** Top-1 (`-7.09 pp` vs Khana test), **100.00%** Top-3 (`data/processed/stage3_eval.json`). Stage 2 phone domain shift awaits scale photos |
| 5 | Confusion matrix + per-class accuracy | ✅ Done (`MobileNetV3`) | Models Lead | `khana_30_test` (`n=7936`): **88.04%** Top-1, **96.51%** Top-3, **88.57%** macro acc; `30/30` classes `>=70%`; saved `docs/figures/stage3_confusion_matrix.png` |
| 6 | Inference latency benchmark | ✅ Done (`MobileNetV3`) | Models Lead | Batch-1 latency (`50` runs): CPU `12.73 ms` (`p95=14.24 ms`); RTX 5050 GPU `6.58 ms` (`p95=8.82 ms`) |
| 7 | Model selection decision documented | ⚠️ Partial (`MobileNetV3`) | Models Lead | Selected `mobilenetv3_large_100` for real-time demo (`<13 ms` CPU / `<7 ms` GPU, `96.51%` Top-3); final comparison vs ResNet-50 & ConvNeXt-Small awaits training |
| 8 | Top-3 + confidence threshold implemented | ✅ Tooling Done | Models Lead | `src/models/predictor.py` (`<0.70` -> `needs_user_confirmation`) tested |

---

## 📋 Weeks 7–10 — Stage 4: Portion Estimation (Core Contribution)

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | Prior-only baseline | ✅ Tooling Done | Systems Lead | `src/models/portion_prior.py` computes serving-unit priors + baseline evaluation; awaits weighed val photos |
| 2 | Geometry layer (GrabCut + ellipse fit) | ✅ Tooling Done | Systems Lead | `src/segmentation/geometry.py` + `recipes/dish_portions_metadata.csv` (₹5 coin calibration, ellipse tilt, ±40% clamp) tested |
| 3 | Annotate ~200 photos with masks | ❌ Not Started | All | Awaits Stage 2 photos |
| 4 | Fine-tune U-Net/DeepLabV3 segmentation | ⚠️ Code Ready | Models Lead | `src/segmentation/segmenter.py` (DeepLabV3/U-Net trainer, IoU/Dice, GrabCut baseline) tested; awaits masks + `torch` |
| 5 | Portion regressor (ConvNeXt features → grams) | ⚠️ Code Ready | Models Lead | `src/models/portion_regressor.py` + `train_portion_regressor.py` (frozen ConvNeXt + dish one-hot MLP, Huber loss) tested; awaits `torch` + train photos |
| 6 | Fusion grid search | ✅ Tooling Done | Systems Lead | `src/models/portion_fusion.py` implements 66-point simplex grid search + residual uncertainty bands; tested |
| 7 | Ablation table complete | ⚠️ Code Ready | Systems Lead | `src/models/run_stage4_ablation.py` writes §4.2 table, plots & failure CSV from val predictions; awaits Stage 2/4 run |
| 8 | Bland-Altman + scatter plots | ✅ Tooling Done | Systems Lead | `compute_bland_altman_stats` + `save_portion_diagnostic_plots` implemented & tested |
| 9 | Failure case gallery (worst 10) | ⚠️ Code Ready | All | `run_stage4_ablation.py` exports `stage4_worst10_failures.csv`; awaits Stage 4 evaluation |

---

## 📋 Weeks 10–12 — Stage 5: LLM Benchmark

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | Prompt variant pre-registered | ❌ Not Started | Systems Lead | `benchmark/PROMPTS.md` ready; team must check Variant A/B pre-registration box before running |
| 2 | `run_llms.py` batch runner | ✅ Tooling Done | Systems Lead | `src/benchmark/run_llms.py` + `parsers.py` support GPT-4o & Gemini (`temperature=0`, retries, JSONL resume); awaits API keys & test images |
| 3 | `metrics.py` unified metrics | ✅ Tooling Done | Systems Lead | `src/benchmark/metrics.py` + `compare_systems.py` (MAE, MAPE, RMSE, %±20%, macro MAEs, portion breakdown) tested |
| 4 | Full benchmark run (all systems, 100 images) | ❌ Not Started | Systems Lead | Awaits Stage 2 test split & API run |
| 5 | Constrained refiner experiment (30 images) | ⚠️ Stress Test Done | Systems Lead | `src/benchmark/refiner.py` + `run_refiner_experiment.py` verified on 8 deterministic cases (MAE 131.48 → 33.49 kcal); awaits 30 weighed photos |
| 6 | Second prompt variant run (robustness) | ❌ Not Started | Systems Lead | Awaits main benchmark |
| 7 | Benchmark master table + boxplots | ⚠️ Code Ready | Systems Lead | `compare_systems.py` + `plots.py` (`plot_error_boxplot`) tested & wired into `run_benchmark.py`; awaits JSONL predictions |
| 8 | Error-vs-portion analysis | ✅ Tooling Done | Systems Lead | `breakdown_by_portion_size` + `plot_error_vs_portion_size` implemented & tested |
| 9 | Qualitative figure (6 images × all systems) | ⚠️ Code Ready | All | `save_qualitative_panel` in `src/benchmark/plots.py` tested; awaits multi-system predictions |

---

## 📋 Weeks 12–14 — Stage 6: App, Integration & Paper

| # | Task | Status | Owner | Notes |
|---|------|--------|-------|-------|
| 1 | FastAPI `/predict` endpoint | ✅ Prototype Done | Systems Lead | `src/app/backend/main.py` (`/health`, `/dishes`, `/estimate`, `/predict`, `/refine`, CORS + optional `dist/` static mount) tested |
| 2 | Constrained refiner endpoint | ✅ Prototype Done | Systems Lead | `/refine` wired to `src/benchmark/refiner.py` with ±30% clamp verified |
| 3 | React frontend | ✅ Built (`dist/`) | Systems Lead | `src/app/frontend/` built cleanly (`vite build` -> `dist/`); FastAPI mounts `/` automatically when `dist/` exists, or dev mode via `npm run dev` |
| 4 | Deploy demo (HF Spaces / lab server) | ❌ Not Started | Systems Lead | Pending |
| 5 | Paper: Methods §3 | ⚠️ Draft v0 Ready | All | Drafted in `docs/papers/PAPER_DRAFT_v0.md`; refine with Stage 2–4 empirical details once collected |
| 6 | Paper: Results §4 | ⚠️ Draft v0 Updated | All | §4.1 INDB, §4.2 Stage 3 MobileNetV3 (`88.04%` Top-1, latency, web domain shift) & §4.5 stress test filled; §4.3–4.4 carry `[PENDING]` for scale photos |
| 7 | Paper: Intro §1 | ⚠️ Draft v0 Ready | All | Drafted in `docs/papers/PAPER_DRAFT_v0.md` |
| 8 | Paper: Related Work §2 | ✅ Draft Done | All | `docs/papers/RELATED_WORK_DRAFT_v0.md` + 14-paper bibliography linked into `PAPER_DRAFT_v0.md` |
| 9 | Paper: Discussion §5 | ⚠️ Draft v0 Ready | All | Honest limitations + clinical safety bounds drafted in `PAPER_DRAFT_v0.md` |
| 10 | Internal review + guide feedback | ❌ Not Started | All | Each member reads draft cold once Results §4.2–4.4 populate |
| 11 | Repo public with README + reproducibility | ⚠️ Runner Ready | All | `run_benchmark.py` executes Stage 1, refiner stress test, Stage 4/5 auto-aggregation, and `web_estimated` audit; remote release pending |

---

## 📈 Overall Progress

| Phase | Status | Completion |
|-------|--------|------------|
| Week 0 — Pre-Project Setup | ✅ Done | 100% (automated setup & all manual setup items marked complete) |
| Week 1 — Literature & Scope | ✅ Done | 100% (literature, frozen scope, Khana overlap, 52-row IFCT + 15-row CoFID/USDA lookups complete) |
| Weeks 2–3 — Nutrition Backbone | ✅ Software & Sourcing Done | ~90% (all 30 dishes sourced `medium`, sanity check vs INDB + Chiplonkar 3-dish replication + tests pass; Stage 2 canteen weighing will upgrade recipes to `high`) |
| Weeks 3–5 — Weighed Photos | 🔧 Tooling & Audit Ready | ~40% (protocol, schema, QA, splitter, SHA-256 manifest & `web_estimated` 412-image audit done; physical 400+ scale photo capture remaining) |
| Weeks 5–7 — Dish Recognition | 🔧 MobileNetV3 Done | ~65% (131k Khana splits, MobileNetV3 trained `87.89%` val / `88.04%` test Top-1, `96.51%` Top-3, confusion matrix, CPU/GPU latency & web domain test complete; ResNet-50 & ConvNeXt-Small remaining) |
| Weeks 7–10 — Portion Estimation | 🔧 Code Ready | ~40% (prior, geometry, segmenter, regressor trainer, 66-point fusion, Stage 4 ablation & Bland-Altman code tested; training & masks await photos) |
| Weeks 10–12 — LLM Benchmark | 🔧 Harness & Plots Ready | ~40% (metrics, parsers, batch runner, refiner stress experiment, boxplots/bars/qualitative panel tested; awaits weighed test images & API keys) |
| Weeks 12–14 — App & Paper | 🔧 App Built & Draft Updated | ~60% (FastAPI + built React UI `dist/`, `run_benchmark.py` & `PAPER_DRAFT_v0.md` w/ Stage 3 results complete; Stage 4/5 results & deployment remaining) |
