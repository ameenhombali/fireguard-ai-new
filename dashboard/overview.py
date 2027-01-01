"""PAGE 1: OVERVIEW dashboard view — integrates real Phase 3, 4, and 7 outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.benchmarking import load_saved_benchmark_results
from modules.fire_simulation import (
    CELL_SIZE_METERS,
    GRID_SIZE,
    STEP_MINUTES,
    TOTAL_AREA_KM2,
    SimulationState,
)
from modules.prediction import load_saved_evaluation

SUMMARY_JSON_PATH = Path("data/processed/viirs_india_summary.json")
MONTHLY_CSV_PATH = Path("data/processed/viirs_monthly_counts.csv")


def _load_viirs_summary() -> Optional[dict]:
    if not SUMMARY_JSON_PATH.exists():
        return None
    with SUMMARY_JSON_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_overview_page(sim_state: SimulationState, agents: list) -> None:
    """Render the integrated system overview using actual calculated metrics only."""
    st.title("FIREGUARD AI — Mission Overview")
    st.caption("MISSION 01: THE FIRELINE · Autonomous Wildfire Prediction & Containment Intelligence")

    summary = _load_viirs_summary()
    eval_data = load_saved_evaluation()
    _, bench_summary = load_saved_benchmark_results()

    if summary is None:
        st.warning(
            "Processed NASA VIIRS summary not found in `data/processed/`. "
            "Run `python -m modules.viirs_pipeline` to populate real dataset metrics."
        )
    else:
        total_rows = summary["total_raw_rows"]
        tb = summary["temporal_bounds"]
        sb = summary["spatial_bounds"]
        type_counts = summary["type_counts"]
        veg_count = type_counts.get("0", 0)
        static_count = type_counts.get("2", 0)
        total_missing = sum(summary["missing_values_raw"].values())
        exact_dups = summary["exact_duplicates_removed"]

        st.subheader("Official NASA VIIRS NOAA-20 Dataset Summary")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Records Processed", f"{total_rows:,}", "Zero missing values" if total_missing == 0 else f"{total_missing} missing")
        d2.metric("Date Range", f"{tb['min_date']} → {tb['max_date']}", "6 years (India)")
        d3.metric("Presumed Veg. Hotspots", f"{veg_count:,}", "type == 0")
        d4.metric("Static Land Sources", f"{static_count:,}", "type == 2 (non-wildfire)")

        d5, d6, d7 = st.columns(3)
        d5.metric(
            "Geographic Coverage",
            f"{sb['lat_min']:.2f}°–{sb['lat_max']:.2f}°N",
            f"{sb['lon_min']:.2f}°–{sb['lon_max']:.2f}°E",
        )
        d6.metric(
            "Data Quality",
            f"{exact_dups} exact dupes",
            f"{summary['invalid_rows_removed']} invalid rows removed",
        )
        if eval_data is not None:
            pr_auc = eval_data["test_2025_metrics_threshold_0_5"]["pr_auc"]
            d7.metric("Baseline Model (2025 PR-AUC)", f"{pr_auc:.4f}", "HGB VIIRS-only")
        else:
            d7.metric("Baseline Model", "Not trained")

        if MONTHLY_CSV_PATH.exists():
            monthly_df = pd.read_csv(MONTHLY_CSV_PATH)
            fig_m = go.Figure()
            fig_m.add_trace(
                go.Bar(
                    x=monthly_df["year_month"],
                    y=monthly_df["detections"],
                    marker_color="#F97316",
                    name="Monthly Detections",
                )
            )
            fig_m.update_layout(
                title="NASA VIIRS Monthly Hotspot Detections (India, 2020–2025)",
                xaxis_title="Month",
                yaxis_title="Detections",
                template="plotly_dark",
                height=310,
                margin=dict(l=40, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_m, width="stretch")

    st.divider()
    st.subheader("Live Simulation & Autonomous Fleet Status")
    active_agents = sum(1 for a in agents if a.remaining_resources > 0)
    total_resources = sum(a.remaining_resources for a in agents)
    max_resources = sum(a.max_resources for a in agents)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Simulation Area", f"{TOTAL_AREA_KM2:.2f} km²", f"{GRID_SIZE} × {GRID_SIZE} · {CELL_SIZE_METERS}m cell")
    s2.metric("Current Burned Area", f"{sim_state.burned_area_km2:.2f} km²", f"{sim_state.burned_cells} cells")
    s3.metric("Active Fire Cells", f"{sim_state.burning_cells}", f"Step {sim_state.step} ({sim_state.elapsed_minutes} min)")
    s4.metric("Active Agents / Water", f"{active_agents}/{len(agents)}", f"{total_resources:.0f}/{max_resources:.0f} units")

    st.divider()
    left, right = st.columns(2)
    with left:
        st.subheader("Mandatory Specifications")
        st.markdown(
            f"""
- **Grid Resolution:** `{GRID_SIZE} × {GRID_SIZE}` cells (4,096 cells total)
- **Cell Size:** `{CELL_SIZE_METERS} metres` (`0.01 km²` per cell)
- **Simulation Interval:** `{STEP_MINUTES} minutes` per step
- **Execution Mode:** 100% Local / Offline
            """
        )
    with right:
        st.subheader("Phase 7 Benchmark Summary")
        if bench_summary is not None:
            wc = bench_summary.get("winner_counts", {})
            st.markdown(
                f"""
- **Paired Experiments:** `{bench_summary['total_paired_experiments']}` (`{bench_summary['total_episodes_run']}` episodes)
- **Optimised Wins:** `{wc.get('optimised', 0)}`
- **Baseline Wins:** `{wc.get('baseline', 0)}`
- **Ties:** `{wc.get('tie', 0)}`
                """
            )
        else:
            st.info("Benchmark summary not found. Run Phase 7 on **5. Resource Optimisation**.")
