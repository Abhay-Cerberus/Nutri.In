# Weighed Photo Collection Protocol

> **Document for Paper §3.1 — Dataset & Collection Protocol**
> **Stage:** Stage 2 — Weighed Photo Dataset (Weeks 3–5)

---

## 1. Objective

Collect **450+ weighed single-dish Indian food photographs** across the 30 frozen dishes in [SCOPE.md](../../SCOPE.md) to support:
1. Domain-shift evaluation of dish classifiers trained on web-scraped Khana images (Stage 3).
2. Training and validation of monocular portion-estimation models (Stage 4).
3. A **checksum-frozen 100-image benchmark test set** for apples-to-apples comparison between Nutri.In and multimodal LLMs (Stage 5).

---

## 2. Equipment & Reference Standard

- **Camera:** Smartphone rear camera (minimum 1080p, no beauty/food oversaturation filters, flash off unless testing flash condition).
- **Scale:** Digital kitchen scale with **±1 g resolution** and >=2 kg capacity, zeroed (tared) with the empty plate before plating food.
- **Standard Serviceware:** Three consistent plates/bowls where available (small `katori`, medium mess plate, large `thali` plate) whose tare weights are logged once per session.
- **Physical Scale Reference:** A **₹5 coin (25.0 mm diameter)** placed cleanly next to the plate/food on the **same horizontal surface plane** in every photograph. Ensure the coin is unobstructed and not tilted.

---

## 3. Sampling Design

- **Target Count:** **450 images** (**~15 images per dish** × 30 frozen dishes; minimum acceptance criterion: **≥400 usable photos**, **≥12 per dish**).
- **Portion Spread (per dish):**
  - ~5 **small** portions (~0.5×–0.7× standard serving)
  - ~5 **medium** portions (~1.0× standard serving)
  - ~5 **large** portions (~1.3×–1.6× standard serving)
- **Environmental Diversity:**
  - **Lighting (≥3 conditions per dish):** `indoor_natural` (window/daylight), `indoor_artificial` (mess/canteen fluorescent/LED), `outdoor_or_flash` (outdoor shade or camera flash).
  - **Camera Angles (≥2 angles per dish):** `top` (~90° overhead), `45deg` (~45° dining-table perspective), optionally `side` (~15°–30° for mounded/layered height visibility).
  - **Locations:** Collect across ≥3 different table/counter surfaces to prevent background overfitting.

---

## 4. Per-Photo Capture Procedure

1. Place the empty plate/bowl on the kitchen scale and press **TARE** (`0 g`).
2. Plate the food portion cleanly (single dish only — multi-item thalis are out of scope).
3. Record **`true_cooked_grams`** immediately from the scale reading.
4. Place the **₹5 coin (25 mm)** beside the food/plate on the supporting surface.
5. Capture the photograph (verify focus/sharpness on device; retake if motion-blurred).
6. Save using the naming convention below and log the row immediately in `data/raw/weighed_photos/annotations.csv`.

### Raw-Weighing Subset (~50 dishes)
For ~50 dishes (prioritizing high-uncertainty recipes in `recipes/recipes.json`):
1. Weigh each raw ingredient individually before cooking and record `raw_total_grams`.
2. Weigh the full cooked output (`cooked_total_g` for `recipes.json`) and set `raw_weighed=true`.
3. Update corresponding recipe entries in `recipes/recipes.json` and upgrade `confidence` tags.

---

## 5. File Naming & Annotation Schema

### Naming Convention
```text
{dish_id}_{portion_size}_{angle}_{seq:03d}.jpg
```
- `dish_id`: exact `dish_id` from `SCOPE.md` (e.g., `palak_paneer`, `masala_dosa`)
- `portion_size`: `small`, `medium`, or `large`
- `angle`: `top`, `45deg`, or `side`
- `seq`: zero-padded 3-digit sequence (`001`, `002`, ...)

Example: `palak_paneer_medium_45deg_004.jpg`

### Master CSV Columns (`data/raw/weighed_photos/annotations.csv`)
| Column | Allowed Values / Format | Required |
|---|---|---|
| `image_id` | Unique ID matching filename stem | Yes |
| `filename` | Image filename relative to `data/raw/weighed_photos/` | Yes |
| `dish_id` | One of 30 frozen IDs in `SCOPE.md` | Yes |
| `true_cooked_grams` | Positive float (grams, scale reading) | Yes |
| `portion_size` | `small`, `medium`, `large` | Yes |
| `plate_type` | `katori`, `medium_plate`, `large_thali`, `bowl`, `other` | Yes |
| `lighting` | `indoor_natural`, `indoor_artificial`, `outdoor`, `flash` | Yes |
| `angle` | `top`, `45deg`, `side` | Yes |
| `reference_object_present` | `true` / `false` (₹5 coin visible) | Yes |
| `raw_weighed` | `true` / `false` | Yes |
| `raw_total_grams` | Float (grams) or blank if `raw_weighed=false` | Conditional |
| `collector` | Team member initials (`A`, `B`, `C`) | Yes |
| `timestamp` | ISO-8601 date/time (`YYYY-MM-DDTHH:MM:SS`) | Yes |
| `notes` | Any occlusion, spilling, or recipe variant notes | Optional |

---

## 6. Consent, Privacy & Ethics

- Photograph plates only — avoid faces, student ID cards, and identifiable bystanders.
- If hands/arms appear in frame, obtain a signed consent form or retake the photo cleanly.
- Strip GPS/location EXIF tags before sharing or publishing the dataset.

---

## 7. Quality Assurance & Sacred Test Split

Before finalizing splits, run the automated QA pipeline:
```bash
python -m src.utils.dataset_qa --csv data/raw/weighed_photos/annotations.csv --images-dir data/raw/weighed_photos
```
QA verifies:
- Zero missing `true_cooked_grams` and 100% valid `dish_id`s
- All image files readable and non-empty
- Laplacian-variance blur screening (retake flagged blurry images)
- Exact (SHA-256) and near-duplicate (dHash) detection
- Minimum per-dish and portion-size coverage

Then generate the stratified split (`Train 250 / Val 100 / Test 100`) and freeze the test checksum manifest:
```bash
python -m src.utils.split_weighed_photos --csv data/raw/weighed_photos/annotations.csv --images-dir data/raw/weighed_photos --out-dir data/splits
```

> **Sacred Test Rule:** `data/splits/weighed_test.csv` and `data/splits/test_set_manifest.sha256` are frozen immediately upon creation. Never train, tune hyperparameters, or adjust fusion weights on the 100 test images. Verify integrity before Stage 5 benchmarking with `--verify`.

