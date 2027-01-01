# FIREGUARD AI Architecture

## Core Design Principles

1. **Separation of Concerns:** All computation lives in `modules/`. All UI rendering lives in `dashboard/`. `app.py` connects them.
2. **Offline-First:** Zero paid APIs, zero external HTTP requests required at runtime.
3. **Strict Data Honesty:** If `data/raw/` is empty, the platform explicitly reports missing official datasets instead of inventing columns, training fake models, or fabricating accuracy metrics.
4. **Reproducibility:** Simulation and evaluation accept explicit random seeds (`seed: int`).

## Mandatory Spatial & Temporal Constants

Defined in `modules/fire_simulation.py` and shared across the entire project:

- `GRID_SIZE = 64` (`64 × 64 = 4,096` cells)
- `CELL_SIZE_METERS = 100` (`10,000 m² = 0.01 km²` per cell)
- `TOTAL_AREA_KM2 = 40.96`
- `STEP_MINUTES = 10`

## Dashboard Pages

1. **Overview** (`dashboard/overview.py`)
2. **Fire Simulation** (`dashboard/simulation_view.py`)
3. **Fire Prediction** (`dashboard/prediction_view.py`)
4. **Autonomous Firefighting** (`dashboard/agents_view.py`)
5. **Resource Optimisation** (`dashboard/analytics.py` → `render_optimization_page`)
6. **Analytics** (`dashboard/analytics.py` → `render_analytics_page`)
