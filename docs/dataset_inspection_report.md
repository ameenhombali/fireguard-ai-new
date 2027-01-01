# NASA VIIRS NOAA-20 Active Fire Dataset Inspection Report

**Dataset:** `data/raw/fire_archive_J1V-C2_44094.csv` (extracted from `data/raw/DL_FIRE_J1V-C2_44094.zip`; both raw files preserved untouched)
**Processed Output:** `data/processed/viirs_india_2020_2025_cleaned.parquet`
**Auxiliary Summaries:**
- `data/processed/viirs_india_summary.json`
- `data/processed/viirs_monthly_counts.csv`
- `data/processed/viirs_grid_summary_1deg.csv`

---

## 1. File Size & Processing Method

| Metric | Value |
| --- | --- |
| Raw CSV size | `296,226,115` bytes (~282.5 MB) |
| Cleaned Parquet size | `67,135,857` bytes (~64.0 MB, Snappy-compressed) |
| Total raw records | `3,691,147` |
| Chunks processed (`250,000` rows/chunk) | `15` |
| Actual columns verified | `15` |

**Verified Columns:**
`latitude`, `longitude`, `brightness`, `scan`, `track`, `acq_date`, `acq_time`, `satellite`, `instrument`, `confidence`, `version`, `bright_t31`, `frp`, `daynight`, `type`

All rows share: `satellite = N20`, `instrument = VIIRS`, `version = 2`.

---

## 2. Data Quality, Validation & Duplicates

| Check | Count | Notes |
| --- | ---: | --- |
| Missing values (across all 15 columns) | `0` | Complete dataset |
| Invalid latitude (outside `[-90, 90]`) | `0` | Observed range: `8.03679` to `34.76017` |
| Invalid longitude (outside `[-180, 180]`) | `0` | Observed range: `68.50005` to `97.20707` |
| Outside India bounding box (`6–38°N, 68–98°E`) | `0` | All rows fall inside India's bbox |
| Invalid `acq_date` | `0` | Observed range: `2020-01-01` to `2025-12-31` |
| Invalid `acq_time` (HHMM UTC) | `0` | Zero-padded strings preserved (e.g., `0607`) |
| Negative `frp` | `0` | Valid |
| Zero `frp` | `316` | Kept (valid sensor reading; flagged in report) |
| Exact duplicates (all 15 raw columns) | `0` | None removed |
| Spatiotemporal duplicates (same `lat, lon, acq_date, acq_time`) | `1` | Flagged only; not removed (may differ in sensor channel/FRP) |
| Total cleaned records saved | `3,691,147` | No valid observation was removed |

---

## 3. Detection Confidence, Day/Night & Hotspot Type

> **Important Scientific Caution:** Not every satellite hotspot is a confirmed wildfire. In NASA VIIRS data, `type = 2` denotes static land thermal sources (industrial flares, power plants, etc.), and `type = 0` denotes *presumed* vegetation fires (which still include agricultural residue burning).

### Confidence (`confidence`)
| Code | Meaning | Count | Share |
| --- | --- | ---: | ---: |
| `n` | Nominal | `2,968,675` | `80.43%` |
| `l` | Low | `627,229` | `16.99%` |
| `h` | High | `95,243` | `2.58%` |

### Day / Night (`daynight`)
| Code | Meaning | Count | Share |
| --- | --- | ---: | ---: |
| `D` | Daytime | `2,609,220` | `70.69%` |
| `N` | Nighttime | `1,081,927` | `29.31%` |

### Inferred Hotspot Type (`type`)
| Code | Meaning (NASA FIRMS) | Count | Share |
| --- | --- | ---: | ---: |
| `0` | Presumed vegetation fire | `3,264,222` | `88.43%` |
| `2` | Other static land source | `419,751` | `11.37%` |
| `3` | Offshore | `7,150` | `0.19%` |
| `1` | Active volcano | `24` | `<0.01%` |

---

## 4. FRP & Brightness Temperature Ranges

- **FRP (`frp`, MW):** min `0.0`, max `2,160.96`, mean `6.197`
  - Approximate percentiles (2% uniform sample): median `3.56`, p90 `11.20`, p95 `16.93`, p99 `49.673`
- **Brightness (`brightness`, K):** `207.93` to `367.00`
- **Brightness T31 (`bright_t31`, K):** `235.11` to `379.69`

---

## 5. Temporal Patterns (Yearly & Monthly)

### Yearly Detections
| Year | Detections |
| --- | ---: |
| `2020` | `494,734` |
| `2021` | `764,797` |
| `2022` | `606,855` |
| `2023` | `591,145` |
| `2024` | `578,062` |
| `2025` | `655,554` |

### Monthly Seasonality Highlights (2020–2025 combined)
- **Peak fire season (Mar–Apr):** March (`975,886`) and April (`835,678`) account for **49.1%** of all detections.
- **Secondary peak (Nov):** `431,333` detections.
- **Monsoon trough (Jul–Aug):** July (`16,208`) and August (`14,377`).
- **Highest single month:** `2021-03` (`289,218` detections).
- **Lowest single month:** `2020-08` (`1,698` detections).

---

## 6. Geographical Summary (Top 10 `1° × 1°` Cells)

| Rank | Lat Bin (°N) | Lon Bin (°E) | Detections | Mean FRP (MW) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | `30` | `75` | `111,501` | `7.283` |
| 2 | `23` | `86` | `96,880` | `2.479` |
| 3 | `30` | `74` | `81,856` | `7.982` |
| 4 | `31` | `75` | `60,111` | `6.271` |
| 5 | `21` | `83` | `52,148` | `3.808` |
| 6 | `20` | `85` | `50,924` | `2.854` |
| 7 | `22` | `77` | `48,692` | `5.097` |
| 8 | `19` | `80` | `47,599` | `4.750` |
| 9 | `18` | `80` | `47,455` | `4.436` |
| 10 | `30` | `76` | `47,448` | `6.232` |

*Note:* The top-ranked `1° × 1°` cells in the `30°–31°N, 74°–76°E` band reflect dense seasonal detections (often agricultural burning in northwest India), while `23°N, 86°E` shows a very high count with lower mean FRP (`2.479 MW`) — consistent with persistent static industrial/mining thermal sources (`type = 2`).

---

## 7. How to Integrate into the `64 × 64` Simulation Grid

Because the mandatory simulation domain is **64 × 64 cells at 100 m/cell (`6.4 km × 6.4 km` total area)** and **10-minute intervals**, the full-India VIIRS archive cannot be placed onto one grid directly at 100 m resolution. The correct scientific integration strategy is:

1. **Select a `6.4 km × 6.4 km` Region of Interest (ROI)** around any high-activity hotspot cluster (filtered to `type == 0` presumed vegetation fires and optionally `confidence in {'n', 'h'}`).
2. **Project Historical Detections into Grid Coordinates:** Convert `(latitude, longitude)` within that `6.4 km × 6.4 km` bounding box to `(row, col)` indices in `[0..63, 0..63]` (where each cell = `100 m × 100 m`).
3. **Seed Realistic Ignition Points & Prior Risk:** Use historical detection density in the ROI as a spatial ignition-likelihood prior (or seed real observed ignition points from a chosen date/time).
4. **Calibrate Relative Fire Intensity:** Use `frp` (MW) as a normalized proxy for initial fire intensity on burning cells (explicitly documented as a satellite-derived proxy, not direct ground heat flux).
5. **Respect Temporal Limits:** Polar-orbiting VIIRS passes over a location only ~2× per day (day/night), *not* every 10 minutes. Therefore, VIIRS anchors **ignition locations, historical density, and relative intensity**, while the **10-minute step-by-step spread** is driven by our physics-inspired simulation engine.
6. **Note on Missing Weather/Terrain Variables:** This CSV contains satellite thermal detections only — it does **not** include wind speed/direction, humidity, temperature, fuel moisture, vegetation class, or terrain slope. Those inputs must come from separate official/weather/DEM datasets or clearly labelled scenario parameters.
