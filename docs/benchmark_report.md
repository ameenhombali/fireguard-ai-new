# FIREGUARD AI — Phase 7 Multi-Scenario Benchmark Report

**Module:** `modules/benchmarking.py`
**Saved Results:**
- `data/processed/phase7_benchmark_results.csv`
- `data/processed/phase7_benchmark_summary.json`

All experiments used the real `64 × 64` (100 m / 10 min) simulation engine and real `FirefightingAgent` fleet. Every paired comparison ran **identical scenario, random seed, and starting fleet**.

---

## 1. Overall Results (30 Paired Experiments = 60 Episodes)

- **Seeds:** `42`, `7`
- **Fleet Configs:** `(2 agents, 100 water)`, `(4 agents, 100 water)`, `(6 agents, 150 water)`
- **Winners (by containment, burned area, remaining active fires, containment time):**
  - **`optimised` won:** `18` / `30`
  - **`baseline` won:** `9` / `30`
  - **`tie`:** `3` / `30`

---

## 2. Mean Results — 4 Agents, 100 Water Capacity per Agent

| Scenario | Strategy | Burned Area (km²) | Active Fires Left | Water Consumed | Cells Suppressed | Travel Dist (cells) | Efficiency (cells/water) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small Wildfire | `baseline` | **`0.010`** | `0.0` | `18.0` | `3.0` | `90.54` | `0.167` |
| Small Wildfire | `optimised` | `0.015` | `0.0` | `15.0` | `2.5` | `92.08` | `0.167` |
| Medium Wildfire | `baseline` | `0.125` | `0.0` | `201.0` | `33.5` | `152.88` | `0.167` |
| Medium Wildfire | `optimised` | **`0.100`** | `0.0` | **`123.0`** | `20.5` | `156.28` | `0.167` |
| Large Wildfire | `baseline` | `2.545` | `78.5` | `332.0` | `56.0` | `160.94` | `0.168` |
| Large Wildfire | `optimised` | **`1.010`** | **`9.0`** | **`263.0`** | `44.5` | `194.73` | `0.168` |
| Multiple Simultaneous Wildfires | `baseline` | `2.070` | `84.5` | `362.0` | `61.0` | `168.43` | `0.168` |
| Multiple Simultaneous Wildfires | `optimised` | **`0.300`** | **`0.0`** | **`183.0`** | `30.5` | `155.79` | `0.167` |
| High-Wind Wildfire | `baseline` | `4.670` | `124.0` | `400.0` | `68.0` | `177.77` | `0.170` |
| High-Wind Wildfire | `optimised` | **`0.925`** | **`22.5`** | **`302.0`** | `51.0` | `205.77` | `0.168` |

---

## 3. Which Strategy Performs Best & Remaining Limitations

- **Multi-front, large, and high-wind fires:** `optimised` performs substantially better because target deconfliction prevents agents from clustering on one fire while other outbreaks grow unchecked.
- **Small single-ignition fires:** `baseline` can tie or slightly beat `optimised` because choosing the nearest cell avoids minor detours from risk-weighting.
- **Remaining limitations:**
  - Resource efficiency (`cells_suppressed / water_consumed`) is nearly constant (~`0.167`) because every drop currently uses a fixed `6.0` water cost regardless of local fire intensity.
  - Scenarios use synthetic weather/fuel/elevation assumptions (not live weather feeds or DEM rasters).
  - Agents do not yet refill water tanks at a depot during long episodes.
