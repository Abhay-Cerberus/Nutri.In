# Stage 5 Constrained Refiner Comparison

- **Source mode:** `synthetic_stress_cases`
- **Clamp bounds:** `0.7x` to `1.3x`
- **Clamped cases:** `8/8` (100.0%)

| Variant | Portion MAE (g) | Calorie MAE (kcal) | Max Calorie Error (kcal) | % within ±20% |
|---|---:|---:|---:|---:|
| Initial estimate (no refiner) | 36.25 | 65.31 | 91.6 | 50.0% |
| Unconstrained refiner | 75.56 | 131.48 | 277.1 | 0.0% |
| Constrained refiner ([0.70, 1.30]) | 18.88 | 33.49 | 58.4 | 100.0% |
