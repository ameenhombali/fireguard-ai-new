"""PAGE 2: FIRE SIMULATION dashboard view."""

from __future__ import annotations

import time

import plotly.graph_objects as go
import streamlit as st

from modules.fire_simulation import (
    CELL_SIZE_METERS,
    GRID_SIZE,
    SCENARIO_PRESETS,
    STEP_MINUTES,
    SimulationState,
    WeatherConfig,
    create_scenario_simulation,
    ignite_cell,
    step_simulation,
)

STATE_COLORSCALE = [
    [0.00, "#1E293B"],  # 0: Unburned (slate)
    [0.25, "#EF4444"],  # 1: Burning (crimson)
    [0.50, "#52525B"],  # 2: Burned (charcoal)
    [0.75, "#06B6D4"],  # 3: Suppressed (cyan)
    [1.00, "#0F172A"],  # 4: Non-burnable barrier (dark navy)
]


def _build_grid_figure(sim_state: SimulationState, view_mode: str) -> go.Figure:
    if view_mode == "Fire Intensity":
        z_data = sim_state.intensity
        colorscale = "Inferno"
        colorbar_title = "Intensity"
        zmin, zmax = 0.0, 1.0
    elif view_mode == "Fuel Availability":
        z_data = sim_state.fuel_load
        colorscale = "Viridis"
        colorbar_title = "Fuel [0-1]"
        zmin, zmax = 0.0, 1.0
    elif view_mode == "Elevation (m)":
        z_data = sim_state.elevation_m
        colorscale = "Earth"
        colorbar_title = "Elev (m)"
        zmin, zmax = float(sim_state.elevation_m.min()), max(float(sim_state.elevation_m.max()), 1.0)
    else:
        z_data = sim_state.grid
        colorscale = STATE_COLORSCALE
        colorbar_title = "State"
        zmin, zmax = 0, 4

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title=colorbar_title),
            hovertemplate="Row: %{y}<br>Col: %{x}<br>Value: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=(
            f"64 × 64 Wildfire Grid ({GRID_SIZE * CELL_SIZE_METERS / 1000:.1f} km × "
            f"{GRID_SIZE * CELL_SIZE_METERS / 1000:.1f} km) — {view_mode}"
        ),
        xaxis_title="Column (100 m / cell)",
        yaxis_title="Row (100 m / cell)",
        yaxis=dict(autorange="reversed", scaleanchor="x"),
        height=540,
        margin=dict(l=40, r=20, t=55, b=40),
        template="plotly_dark",
    )
    return fig


def render_simulation_page(sim_state: SimulationState) -> None:
    """Render the interactive 64x64 physics-inspired wildfire simulation page."""
    st.title("Fire Simulation")
    st.caption(
        f"Mandatory Grid: {GRID_SIZE} × {GRID_SIZE} cells · {CELL_SIZE_METERS} m/cell · {STEP_MINUTES} min/step"
    )

    st.warning(
        "Simulated Test Scenario Notice: Weather, fuel load, and elevation values below are "
        "configurable scenario assumptions — NOT real-world NASA VIIRS weather or terrain measurements."
    )

    with st.expander("Scenario & Environmental Parameters", expanded=False):
        s1, s2, s3 = st.columns([2, 1, 1])
        with s1:
            preset_name = st.selectbox(
                "Scenario Preset",
                options=list(SCENARIO_PRESETS.keys()),
                index=0,
            )
        with s2:
            seed = int(st.number_input("Random Seed", min_value=0, max_value=99999, value=42))
        with s3:
            ign_row = int(st.number_input("Ignition Row", min_value=0, max_value=GRID_SIZE - 1, value=32))
            ign_col = int(st.number_input("Ignition Col", min_value=0, max_value=GRID_SIZE - 1, value=24))

        w1, w2, w3, w4 = st.columns(4)
        preset_w = SCENARIO_PRESETS[preset_name].weather
        with w1:
            wind_speed = st.slider("Wind Speed (km/h)", 0.0, 60.0, float(preset_w.wind_speed_kmh), 1.0)
        with w2:
            wind_dir = st.slider("Wind Direction (° TO)", 0.0, 359.0, float(preset_w.wind_direction_deg), 5.0)
        with w3:
            temp_c = st.slider("Temperature (°C)", 5.0, 50.0, float(preset_w.temperature_c), 1.0)
        with w4:
            rh_pct = st.slider("Relative Humidity (%)", 5.0, 100.0, float(preset_w.relative_humidity_pct), 1.0)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Load Scenario & Ignite", width="stretch"):
                weather = WeatherConfig(
                    wind_speed_kmh=wind_speed,
                    wind_direction_deg=wind_dir,
                    temperature_c=temp_c,
                    relative_humidity_pct=rh_pct,
                )
                st.session_state["sim_state"] = create_scenario_simulation(
                    preset_name=preset_name,
                    seed=seed,
                    weather_override=weather,
                    ignition_override=[(ign_row, ign_col)],
                )
                st.session_state["sim_running"] = False
                st.rerun()
        with b2:
            if st.button("Ignite Additional Cell", width="stretch"):
                ignite_cell(sim_state, ign_row, ign_col)
                st.rerun()

    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1, 1, 1, 1, 1.6])
    with ctrl1:
        if st.button("Start", width="stretch"):
            if sim_state.burning_cells == 0 and sim_state.step == 0:
                st.session_state["sim_state"] = create_scenario_simulation(
                    preset_name="Calm Dry Forest (Test Scenario)", seed=sim_state.seed
                )
            st.session_state["sim_running"] = True
            st.rerun()
    with ctrl2:
        if st.button("Pause", width="stretch"):
            st.session_state["sim_running"] = False
            st.rerun()
    with ctrl3:
        if st.button("Reset", width="stretch"):
            preset_to_reset = (
                sim_state.scenario_name
                if sim_state.scenario_name in SCENARIO_PRESETS
                else "Calm Dry Forest (Test Scenario)"
            )
            st.session_state["sim_state"] = create_scenario_simulation(
                preset_name=preset_to_reset, seed=sim_state.seed
            )
            st.session_state["sim_running"] = False
            st.rerun()
    with ctrl4:
        if st.button("Next Step", width="stretch"):
            if sim_state.burning_cells == 0 and sim_state.step == 0:
                ignite_cell(sim_state, 32, 24)
            step_simulation(sim_state)
            st.rerun()
    with ctrl5:
        speed = st.slider("Simulation Speed (steps/sec)", min_value=1, max_value=10, value=3, key="sim_speed")

    view_mode = st.radio(
        "Grid Layer",
        options=["Cell States", "Fire Intensity", "Fuel Availability", "Elevation (m)"],
        horizontal=True,
    )

    left, right = st.columns([2.2, 1])
    with left:
        fig = _build_grid_figure(sim_state, view_mode)
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Simulation Timeline")
        st.caption(f"Scenario: `{sim_state.scenario_name}`")
        st.metric("Current Step", sim_state.step)
        st.metric("Elapsed Time", f"{sim_state.elapsed_minutes} min")
        st.metric("Burning Cells", sim_state.burning_cells)
        st.metric("Burned Area", f"{sim_state.burned_area_km2:.2f} km²", f"{sim_state.burned_cells} cells")
        st.metric("Suppressed Cells", sim_state.suppressed_cells)
        st.metric("Non-Burnable Cells", sim_state.non_burnable_cells)
        st.markdown(
            """
**Legend (Cell States):**
- `0` Unburned (Slate)
- `1` Burning (Red)
- `2` Burned (Charcoal)
- `3` Suppressed (Cyan)
- `4` Non-burnable (Dark Navy)
            """
        )

    # Auto-advance cleanly while running
    if st.session_state.get("sim_running", False):
        if sim_state.burning_cells > 0:
            step_simulation(sim_state)
            time.sleep(1.0 / max(speed, 1))
            st.rerun()
        else:
            st.session_state["sim_running"] = False
            st.info("Fire has burned out / been contained.")
