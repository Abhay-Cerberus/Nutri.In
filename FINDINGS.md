# FINDINGS.md — Experiment Log

> **Rule:** Update this file the same day as any result. 10 minutes of discipline saves a week of writing.
> This file *is* your results section's raw material.

---

## Log Format

Each entry follows: `date | stage | what we ran | numbers | surprise? | paper implication`

---

## Entries

### 2026-12-07 | Stage 3 | MobileNetV3-Large Khana-30 Training, Test Evaluation, Latency & Web Domain Shift
- **What we ran:**
  1. Trained `mobilenetv3_large_100` (`4.24M` params) on `khana_30_train` (`63,528` images) + `khana_30_val` (`7,946` images) for 6 epochs (`amp=True`, `batch_size=64`, class-weighted loss capped at `5.0`) -> [mobilenetv3_demo_best.pt](file:///a:/Study/Projects/Nutri.In/weights/mobilenetv3_demo_best.pt) (`87.89%` best val Top-1, `98.65%` val Top-5 in [mobilenetv3_demo_history.json](file:///a:/Study/Projects/Nutri.In/weights/mobilenetv3_demo_history.json)).
  2. Ran `python -m src.models.evaluate_classifier --checkpoint weights\mobilenetv3_demo_best.pt` across `khana_30_test` (`n=7936`) + external Tarla Dalal `web_estimated` matches (`n=21`), exporting [stage3_eval.json](file:///a:/Study/Projects/Nutri.In/data/processed/stage3_eval.json), [stage3_eval_summary.md](file:///a:/Study/Projects/Nutri.In/data/processed/stage3_eval_summary.md), and [stage3_confusion_matrix.png](file:///a:/Study/Projects/Nutri.In/docs/figures/stage3_confusion_matrix.png).
- **Numbers:**
  - `Khana-30 Test (n=7936)`: **Top-1 = `88.04%`**, **Top-3 = `96.51%`**, **Top-5 = `98.32%`**, **Macro Accuracy = `88.57%`**.
  - Per-class spread: **`30/30` classes `>= 70%`** (`0` flagged `<70%`; highest `onion_pakoda` `100.0%`, `chole_bhature` `95.76%`, `hara_bhara_kabab` `95.68%`; hardest gravy classes `fish_curry` `76.13%`, `paneer_masala` `76.90%`, `aloo_gobi` `79.21%`).
  - Batch-1 latency (`50` runs, `10` warmup): **CPU** mean `12.73 ms` (`p50=12.59`, `p95=14.24`); **RTX 5050 Laptop GPU** mean `6.58 ms` (`p50=6.39`, `p95=8.82`).
  - Cross-source `web_estimated` domain test (`n=21`, Tarla Dalal photos): **Top-1 = `80.95%`** (`-7.09 pp` vs Khana test), **Top-3 = `100.00%`**, `<70%` low-confidence gate triggered `2/21` (`chole_bhature`, `pav_bhaji`).
- **Implication:** Confirms interactive sub-15 ms CPU / sub-10 ms GPU inference and demonstrates empirically that Top-3 disambiguation rescues all cross-source Top-1 gravy/plate confusions (`80.95% -> 100.00%` Top-3). Heavier backbones (`resnet50`, `convnext_small`) remain pending longer RTX 5050 training runs.

### 2026-12-06 | Stage 2 | Exploratory `web_estimated` photo audit (`data/raw/weighed_photos/web_estimated`)
- **Action:** Audited the user-added [annotations.csv](file:///a:/Study/Projects/Nutri.In/data/raw/weighed_photos/web_estimated/annotations.csv) and image folder via `python -m src.utils.audit_web_estimated` (report saved to [web_estimated_audit.json](file:///a:/Study/Projects/Nutri.In/data/processed/web_estimated_audit.json)).
- **Image QA:** 412 total rows (`missing=0`, `corrupt=0`, formats `WEBP=365`, `JPEG=47`, `blurry=0` at Laplacian variance `< 50`, `exact_duplicates=0`, `1` near-duplicate pair: `images/photo_0250.webp` and `images/photo_0363.webp` with Hamming distance `0`).
- **Provenance & Scope Finding (Critical):** All 412 rows carry `weight_status = estimated_not_measured` across 7 coarse category-default weight buckets (`40, 60, 80, 130, 150, 200, 250` g; e.g., `150` g appears `154` times). Exact/alias matches to the 30 frozen dishes in `SCOPE.md` cover only `21` images (`18/30` dishes), or `41` images (`20/30` dishes) under substring matching; the remaining ~370–390 images fall outside the frozen 30-dish scope.
- **Policy Decision:** Per [web_estimated README](file:///a:/Study/Projects/Nutri.In/data/raw/weighed_photos/web_estimated/README.md), these photos MUST NOT be used as kitchen-scale ground truth for Stage 2/4/5 training or evaluation; they remain usable only for visual QA stress tests and unmatched pipeline smoke tests. Physical kitchen-scale photo collection (`data/raw/weighed_photos/weighed_metadata.csv`) remains open.

### 2026-12-06 | Stage 1 | Sourced recipe upgrade, FCT completion, and INDB sanity-check comparison

**What we ran:**
1. Decoded IFCT 2017 Table 1 pages (PDF pp. 38–71) directly from `data/raw/ifct/IFCT 2017.pdf` and confirmed via the IFCT Index that besan, rice flour, curd, butter, ghee, cream, white sugar, and cooking oils are absent from Table 1. Expanded `recipes/ifct_lookup.csv` to 52 verified Table 1 entries (adding green/red chillies, coriander/curry leaves, cardamom, cloves, black pepper, fenugreek seeds, groundnut, fresh coconut, cane jaggery, buffalo/cow milk, parboiled rice, red rajmah, dry peas, boiled egg `M004`).
2. Extracted 15 verified non-IFCT ingredients (UK CoFID 2021 & USDA FDC via INDB 2024, Vijayakumar et al., PMC11277795) into `recipes/cofid_usda_lookup.csv`, eliminating all unverified placeholder overrides and ingredient proxies across `recipes/recipes.json`.
3. Aligned all 30 recipes in `recipes/recipes.json` to Indian culinary manual formulations via INDB (`The Art & Science of Cooking`, Khanna et al. 2007; `Basic Food Preparation`, Raina et al. 2011; `OSR`), tagging all 30 as `medium` confidence pending Stage 2 physical canteen weighing (`high`).
4. Populated `recipes/reference_values.csv` with 28 directly checked `INDB 2024` cooked references and ran `python -m src.nutrition.sanity_check` and `python -m src.nutrition.chiplonkar_method_demo`.

**Numbers:**
| Metric | Value |
|--------|-------|
| Verified FCT rows (`IFCT 2017` / `UK CoFID 2021 + USDA FDC`) | 52 / 15 |
| Sourced dishes (`recipes.json`, `medium` confidence) | 30 / 30 (0 unverified overrides) |
| Sanity-check comparisons (`INDB 2024`) | 28 / 30 matched |
| Within ±25% of INDB reference | 18 / 28 (e.g., Idli +0.3%, Navratan Korma +0.6%, Fish Curry +1.5%, Dhokla +2.1%, Rajma Chawal +2.4%, Masala Dosa -3.2%, Biryani +4.4%) |
| Flagged > ±25% (investigated) | 10 / 28 |
| Chiplonkar 3-dish worked examples (raw-sum -> moisture-corrected kcal/100g) | Aloo Paratha: 248.9 -> 236.5; Palak Paneer: 113.5 -> 146.2; Dal Khichdi: 323.0 -> 130.3 |

**Surprise?** Yes — three key findings from the >25% sanity-check investigation:
1. Initial sanity-check flagged `Dhokla` (+53.2%), `Idli` (+25.4%), `Masala Dosa` (+28.6%), and `Seekh Kebab` (+144.4%), revealing missing steaming hydration in our initial `dhokla`/`idli`/`masala_dosa` yields and excessive grilling weight loss in `seekh_kebab`; updating those yields aligned `idli` (+0.3%), `dhokla` (+2.1%), and `masala_dosa` (-3.2%) tightly with INDB.
2. Inspecting `data/raw/indb/INDB.do` (lines 252–266) revealed that INDB divides raw nutrients by un-evaporated raw ingredient weights (including soaking/steaming water) and sums 100% of deep-frying bath oil (`240–480 ml`), producing `675–793 kcal/100g` for `chole_bhature` (`ASC143`), `puri_bhaji` (`ASC107`), `medu_vada` (`BFP436`), `onion_pakoda` (`ASC352`), and `hara_bhara_kabab` (`ASC371`), and `202.3 kcal/100g` for raw-dough `chapati` (`ASC096`).
3. Variant richness accounts for `Palak Paneer` (+88.2% vs low-oil/no-cream textbook `ASC215`), `Pav Bhaji` (+69.3% vs watery `OSR112` containing 972 ml water), `Dal Khichdi` (+27.5% vs lower-ghee `BFP556`), and `Seekh Kebab` (+85.7% grilled chicken vs INDB `BFP199` mutton with 30g lemon).

**Paper implication:** Feeds Paper Methods §3.1, §3.4 (Chiplonkar worked examples + FCT audit), and Results §4.1 (`data/processed/stage1_sanity_check_report.md`). Upgrading `confidence` from `medium` to `high` requires physical canteen/kitchen weighing of raw ingredients and cooked yields in Stage 2.

---

### 2026-12-06 | Stage 3 | Khana dataset integrity audit and split generation

**What we ran:** Audited all 80 class folders in `data/raw/khana/dataset/khana` via `python -m src.models.prepare_khana_splits`, skipping hidden dotfiles, verifying every non-hidden image header/mode with `PIL.Image.verify()`, and generating deterministic stratified splits (`khana_30` at 80/10/10 and `khana_80` at 70/15/15).

**Numbers:**
| Metric | Value |
|--------|-------|
| Total valid images (80 classes) | 131,819 (131,554 RGB JPEG, 265 palette `P` PNG) |
| Total valid images (30 frozen dishes) | 79,410 |
| Hidden macOS junk files skipped (`.DS_Store`, `._*`) | 16,253 |
| Corrupt/unreadable image files | 0 |
| Median image resolution | 500 x 500 px |
| Scope-30 class range (min / max / ratio) | 267 (`amritsari_kulcha`) / 7,884 (`paneer_masala`) / 29.53x |
| `khana_30` stratified split (`seed=42`) | 63,528 train / 7,946 val / 7,936 test |
| `khana_80` stratified split (`seed=42`) | 92,276 train / 19,785 val / 19,758 test |

**Surprise?** Yes — three critical engineering findings:
1. All 131,819 valid image files have **no filename extension**, so standard extension-filtered loaders (`torchvision.datasets.ImageFolder`) fail without a manifest-driven loader (`src/models/dataset.py`).
2. `16,253` macOS AppleDouble (`._*`) and `.DS_Store` files are mixed into the dataset (especially `masala dosa`: 5,894; `pav bhaji`: 4,424; `vada pav`: 2,716; `rasgulla`: 1,151; `dabeli`: 928; `sev puri`: 594; `misal pav`: 543; `puri bhaji`: 1).
3. A `29.53x` class imbalance exists across the 30 target classes, requiring class-weighted loss (`compute_capped_class_weights`) in training.

**Paper implication:** Feeds Methods §3.1 (dataset curation & hygiene) and motivates `ManifestImageDataset` + class weighting for Stage 3 training (`docs/figures/khana_30_class_distribution.png`). Model training itself has not yet run because `torch` is not installed in the active Python environment.

---

### 2026-10-28 | Stage 1 | IFCT lookup source audit

**What we ran:** Matched the ingredient codes used in the draft recipes against Table 1 in the provided IFCT 2017 PDF and transcribed the supported raw-food values into `recipes/ifct_lookup.csv`.

**Numbers:** 31 IFCT rows transcribed with PDF page references. The engine smoke run computed all 30 draft recipes. Their quantities and yields are unmeasured. No cooked-food reference values are loaded, so the accuracy comparison has not been run.

**Surprise?** Yes — several earlier code/name pairs were wrong (for example, H001 is almond, H010 is brown gingelly seed, and M001 is raw whole egg in the IFCT table). These mappings were corrected. Foods without a direct lookup remain explicitly marked as estimates or proxies.

**Paper implication:** Treat the engine outputs as provisional software checks only. Recipe collection and an independently sourced cooked-food comparison are still required before reporting accuracy.

<!-- TEMPLATE for copy-paste:

### YYYY-MM-DD | Stage X | <Brief description>

**What we ran:** ...

**Numbers:**
| Metric | Value |
|--------|-------|
| ... | ... |

**Surprise?** Yes/No — explanation

**Paper implication:** Which section/table this feeds into

---
-->
