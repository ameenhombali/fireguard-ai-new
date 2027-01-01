# FIREGUARD AI — Wildfire Propagation Simulation Model (Phase 5)

**Module:** `modules/fire_simulation.py`

> **Scientific Honesty Notice:**
> This engine is a **physics-inspired probabilistic cellular-automaton simulation** designed for scenario testing, autonomous agent coordination, and strategy benchmarking. It is **not** a calibrated operational wildfire forecast model (such as FARSITE/Rothermel/WRF-SFIRE). The NASA VIIRS dataset supplies historical thermal hotspot detections only — **not** wind, humidity, temperature, fuel moisture, vegetation class, or terrain elevation.

---

## 1. Mandatory Specifications

- **Grid size:** `64 × 64` cells (`4,096` cells total)
- **Cell size:** `100 metres` (`0.01 km²` per cell, `40.96 km²` total area)
- **Step interval:** `10 minutes` per simulation step
- **Reproducibility:** Explicit random seed via `numpy.random.default_rng(seed)`

---

## 2. Cell States

| Code | Constant | Meaning |
| ---: | --- | --- |
| `0` | `CELL_UNBURNED` | Burnable cell with `fuel_load > 0`, not yet ignited |
| `1` | `CELL_BURNING` | Actively burning; spreads to 8 neighbours until fuel depletes |
| `2` | `CELL_BURNED` | Fuel exhausted; cannot re-ignite |
| `3` | `CELL_SUPPRESSED` | Extinguished by firefighting action |
| `4` | `CELL_NON_BURNABLE` | Barrier (`fuel_load == 0`, e.g., river/road/rock); never ignites |

---

## 3. Physics-Inspired Spread Probability

For an actively burning cell $i$ and an unburned burnable 8-neighbour $j$:

$$P(i \to j) = \text{clip}\!\left(P_{\text{base}} \cdot f_{\text{fuel}} \cdot f_{\text{temp}} \cdot f_{\text{hum}} \cdot f_{\text{wind}} \cdot f_{\text{slope}} \cdot f_{\text{dist}},\ 0,\ 0.95\right)$$

- $P_{\text{base}} = 0.16$
- $f_{\text{fuel}} = \text{clip}(\text{fuel\_load}[j], 0, 1)$
- $f_{\text{temp}} = \text{clip}((\text{temp\_c} - 5) / 35, 0.2, 1.5)$
- $f_{\text{hum}} = \text{clip}(1 - 0.8 \cdot (\text{RH} / 100), 0.15, 1.0)$
- $f_{\text{wind}} = \text{clip}(\exp(0.06 \cdot v_{\text{km/h}} \cdot \cos\theta), 0.25, 3.2)$, where $\theta$ is the angle between neighbour direction and wind direction (direction wind blows **toward**, clockwise from North).
- $f_{\text{slope}} = \text{clip}(\exp(2.5 \cdot \text{clip}(\Delta h / d, -0.5, 0.5)), 0.5, 2.5)$
- $f_{\text{dist}} = 1.0$ (cardinal) or $1 / \sqrt{2}$ (diagonal)

Burning duration is `2` to `4` steps (`20`–`40 min`) proportional to local `fuel_load`. Intensity is a normalized proxy in `[0.0, 1.0]`, not real-world heat flux.

---

## 4. Labelled Test Scenario Presets

1. **Calm Dry Forest (Test Scenario)** — 12 km/h East, 33°C, 28% RH, uniform fuel, flat terrain.
2. **High-Wind Ridge (Test Scenario)** — 35 km/h NE, 38°C, 18% RH, dense patchy fuel, rising NE ridge.
3. **Humid Low-Fuel (Test Scenario)** — 6 km/h South, 22°C, 72% RH, sparse fuel, flat terrain.
4. **Barriered Corridor (Test Scenario)** — 22 km/h East, 34°C, 25% RH, non-burnable river/road firebreak with bridge gap.
