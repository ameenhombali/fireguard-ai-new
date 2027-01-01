# FIREGUARD AI — Baseline Spatiotemporal Hotspot Model Report (Phase 4)

**Model:** `HistGradientBoostingClassifier` (Scikit-learn, VIIRS-only baseline)
**Saved Model:** `data/processed/hotspot_model_baseline.joblib`
**Evaluation JSON:** `data/processed/hotspot_model_evaluation.json`
**2025 Risk Map:** `data/processed/risk_map_2025_025deg.csv`

> **Important Scientific Distinction:**
> This model predicts **satellite-detected vegetation-fire hotspot occurrence** (NASA VIIRS NOAA-20, `type == 0`, `confidence in {'n', 'h'}`) at `0.25° × 0.25°` monthly resolution — **NOT** confirmed wildfire ignition on the ground. It does not yet include weather, fuel moisture, vegetation class, or terrain/DEM data.

---

## 1. Dataset Filtering (Preserving All Raw/Excluded Records)

| Stage | Row Count | Notes |
| --- | ---: | --- |
| Total cleaned VIIRS rows | `3,691,147` | Preserved in `viirs_india_2020_2025_cleaned.parquet` |
| Excluded non-vegetation (`type != 0`) | `426,925` | Static land sources (`2`), offshore (`3`), volcano (`1`) |
| Presumed vegetation (`type == 0`) | `3,264,222` | Retained subset |
| Excluded low confidence (`'l'` within `type == 0`) | `610,837` | Excluded from primary model; preserved in parquet |
| **Primary model input rows** | **`2,653,385`** | `type == 0` and `confidence in {'n', 'h'}` |

The raw archive (`data/raw/fire_archive_J1V-C2_44094.csv` and `.zip`) was never modified.

---

## 2. Sampling Methodology & Leak-Free Temporal Split

- **Spatial grid:** `0.25° × 0.25°` cells (~25–28 km).
- **Cell universe:** Defined **strictly from 2020–2024** (`4,500` cells that had ≥ 1 filtered detection during 2020–2024). Zero 2025 information was used to pick cells.
  - Novel 2025 positive cell-months outside the 2020–2024 universe: **`32`** of `24,552` total (`0.13%`).
- **Negative grid samples:** Full Cartesian panel of `(cell ∈ universe, year, month)`. Every cell-month with zero filtered detections is labelled `y = 0`. No synthetic negatives or arbitrary downsampling were used.
- **Temporal split:**
  - **2020:** Used only to compute lag features for 2021.
  - **2021–2024 (Training):** `216,000` rows (`94,467` positive, **`43.73%`** positive rate).
  - **2024 (Threshold validation):** Trained on 2021–2023, selected best-F1 threshold = **`0.3849`** without touching 2025.
  - **2025 (Final temporal test):** `54,000` rows (`24,520` positive, **`45.41%`** positive rate).

### Features Used (Strictly Past / Known Values)
`lat_bin`, `lon_bin`, `month_sin`, `month_cos`, `prev_year_same_month_count`, `prev_year_total_count`, `prev_year_mean_frp`, `prev_year_high_conf_share`, `prev_year_day_share`

*(Modular extension point: external weather, vegetation/fuel, and DEM/slope datasets can be joined by `(lat_bin, lon_bin, year, month)` in a future phase.)*

---

## 3. Actual 2025 Temporal Test Results

| Model | Threshold | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistence Baseline (`prev_year_same_month > 0`) | `0.5000` | `0.7861` | `0.7769` | `0.7815` | `0.7120` | `0.8006` | `0.1973` |
| `HistGradientBoostingClassifier` (default) | `0.5000` | `0.8296` | `0.7914` | `0.8100` | **`0.9014`** | **`0.9120`** | **`0.1189`** |
| `HistGradientBoostingClassifier` (2024-val-tuned) | `0.3849` | `0.7729` | **`0.8587`** | **`0.8136`** | **`0.9014`** | **`0.9120`** | **`0.1189`** |

### Confusion Matrices (2025 Test, `54,000` cell-months)
- **Persistence (`0.50`):** `TN=24,297`, `FP=5,183`, `FN=5,470`, `TP=19,050`
- **HGB (`0.50`):** `TN=25,494`, `FP=3,986`, `FN=5,116`, `TP=19,404`
- **HGB (`0.3849`):** `TN=23,295`, `FP=6,185`, `FN=3,465`, `TP=21,055`

---

## 4. Feature Importance (Permutation PR-AUC Drop on 2025)

| Rank | Feature | Mean PR-AUC Drop |
| ---: | --- | ---: |
| 1 | `prev_year_same_month_count` | `0.17841` |
| 2 | `month_sin` | `0.11557` |
| 3 | `lat_bin` | `0.02660` |
| 4 | `prev_year_total_count` | `0.02455` |
| 5 | `month_cos` | `0.02070` |
| 6 | `lon_bin` | `0.01640` |
| 7 | `prev_year_day_share` | `0.00667` |
| 8 | `prev_year_mean_frp` | `0.00159` |
| 9 | `prev_year_high_conf_share` | `0.00019` |

---

## 5. Limitations & Next Steps

1. **No weather / fuel / terrain features:** Anomalous heatwaves, droughts, wind events, or sudden land-use changes cannot be anticipated from historical fire counts alone.
2. **Coarse resolution vs. simulation grid:** The India-wide baseline runs at `0.25° × 0.25°` monthly resolution; the mandatory `64 × 64` (100 m / 10 min) simulation engine models local propagation after ignition.
3. **Class balance:** Conditioning on the 2020–2024 active-fire cell universe yields a ~44–45% positive rate. Including permanently inactive desert/urban/water cells would sharply lower the positive rate and inflate ROC-AUC/accuracy — PR-AUC on active cells is a stricter, more honest benchmark.
4. **Agricultural residue vs. forest wildfire:** `type == 0` still includes seasonal crop-residue burning (e.g., Punjab/Haryana in Nov). Separating forest vs. cropland requires an external land-cover dataset.
