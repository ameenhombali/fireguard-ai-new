"""PAGES 5 & 6: RESOURCE OPTIMISATION (with Phase 7 Benchmarks) and ANALYTICS views."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.benchmarking import load_saved_benchmark_results, run_full_benchmark_suite
from modules.fire_simulation import SCENARIO_PRESETS, SimulationState
from modules.optimization import compare_strategies, list_strategies


def render_optimization_page() -> None:
    """PAGE 5: Live strategy comparison + Phase 7 multi-scenario benchmarking."""
    st.title("Resource Optimisation & Benchmarking")
    st.caption(
        "Comparing baseline vs. coordinated autonomous firefighting under identical initial conditions"
    )

    strategies = list_strategies()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Baseline Strategy")
        st.write(strategies[0].description)
    with c2:
        st.subheader("Optimised Strategy")
        st.write(strategies[1].description)

    st.divider()
    st.subheader("1. Quick Single-Scenario Comparison")
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 1, 1, 1.2])
    with ctrl1:
        scenario = st.selectbox("Scenario Preset", options=list(SCENARIO_PRESETS.keys()), index=0, key="opt_scenario")
    with ctrl2:
        seed = int(st.number_input("Seed", min_value=0, max_value=99999, value=42, key="opt_seed"))
    with ctrl3:
        max_steps = int(st.number_input("Max Steps", min_value=5, max_value=60, value=25, key="opt_steps"))
    with ctrl4:
        st.write("")
        st.write("")
        run_clicked = st.button("Run Comparison", width="stretch")

    if run_clicked:
        with st.spinner("Running baseline and optimised episodes under identical seeds..."):
            st.session_state["last_comparison"] = compare_strategies(
                scenario_name=scenario,
                seed=seed,
                max_steps=max_steps,
            )

    comp = st.session_state.get("last_comparison")
    if comp is not None:
        base_m = comp["baseline"]["metrics"]
        opt_m = comp["optimised"]["metrics"]
        st.dataframe(pd.DataFrame([base_m.to_dict(), opt_m.to_dict()]), width="stretch", hide_index=True)

    st.divider()
    st.subheader("2. Phase 7 Multi-Scenario Benchmark Suite (5 Scenarios × Fleet Scaling)")
    st.warning(
        "Synthetic Scenario Notice: All benchmark runs use configurable weather/fuel/elevation "
        "presets on the 64 × 64 grid under identical seeds for baseline vs. optimised runs."
    )

    b_col1, b_col2 = st.columns([3, 1.2])
    with b_col2:
        if st.button("Re-Run Full Benchmark Suite", width="stretch"):
            with st.spinner("Running 60 paired benchmark episodes..."):
                run_full_benchmark_suite(save_outputs=True)
            st.rerun()

    bench_df, bench_summary = load_saved_benchmark_results()
    if bench_df is None or bench_summary is None:
        st.info("No saved benchmark results yet. Click **Re-Run Full Benchmark Suite**.")
        return

    winners = bench_summary.get("winner_counts", {})
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Paired Experiments", bench_summary.get("total_paired_experiments", 0))
    w2.metric("Optimised Wins", winners.get("optimised", 0))
    w3.metric("Baseline Wins", winners.get("baseline", 0))
    w4.metric("Ties", winners.get("tie", 0))

    fleet_options = sorted(bench_df["n_agents"].unique().tolist())
    selected_agents = st.selectbox(
        "Filter by Fleet Size (Agents)",
        options=fleet_options,
        index=fleet_options.index(4) if 4 in fleet_options else 0,
    )
    filtered = bench_df[bench_df["n_agents"] == selected_agents]
    agg = (
        filtered.groupby(["scenario", "strategy"], as_index=False)[
            [
                "burned_area_km2",
                "remaining_active_fires",
                "water_consumed",
                "cells_suppressed",
                "travel_distance_cells",
                "resource_efficiency_cells_per_water",
            ]
        ]
        .mean()
        .round(3)
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        fig_area = go.Figure()
        for strat, color in [("baseline", "#F59E0B"), ("optimised", "#06B6D4")]:
            s = agg[agg["strategy"] == strat]
            fig_area.add_trace(
                go.Bar(name=strat.capitalize(), x=s["scenario"], y=s["burned_area_km2"], marker_color=color)
            )
        fig_area.update_layout(
            barmode="group",
            title=f"Mean Burned Area (km²) — {selected_agents} Agents",
            yaxis_title="Burned Area (km²)",
            template="plotly_dark",
            height=380,
        )
        st.plotly_chart(fig_area, width="stretch")

    with ch2:
        fig_water = go.Figure()
        for strat, color in [("baseline", "#F59E0B"), ("optimised", "#06B6D4")]:
            s = agg[agg["strategy"] == strat]
            fig_water.add_trace(
                go.Bar(name=strat.capitalize(), x=s["scenario"], y=s["water_consumed"], marker_color=color)
            )
        fig_water.update_layout(
            barmode="group",
            title=f"Mean Water Consumed — {selected_agents} Agents",
            yaxis_title="Water Units",
            template="plotly_dark",
            height=380,
        )
        st.plotly_chart(fig_water, width="stretch")

    ch3, ch4 = st.columns(2)
    with ch3:
        fig_rem = go.Figure()
        for strat, color in [("baseline", "#EF4444"), ("optimised", "#22D3EE")]:
            s = agg[agg["strategy"] == strat]
            fig_rem.add_trace(
                go.Bar(name=strat.capitalize(), x=s["scenario"], y=s["remaining_active_fires"], marker_color=color)
            )
        fig_rem.update_layout(
            barmode="group",
            title=f"Mean Remaining Active Fires — {selected_agents} Agents",
            yaxis_title="Active Burning Cells",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig_rem, width="stretch")

    with ch4:
        fig_dist = go.Figure()
        for strat, color in [("baseline", "#F59E0B"), ("optimised", "#06B6D4")]:
            s = agg[agg["strategy"] == strat]
            fig_dist.add_trace(
                go.Bar(name=strat.capitalize(), x=s["scenario"], y=s["travel_distance_cells"], marker_color=color)
            )
        fig_dist.update_layout(
            barmode="group",
            title=f"Mean Agent Travel Distance (cells) — {selected_agents} Agents",
            yaxis_title="Cells (100 m each)",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig_dist, width="stretch")

    st.subheader(f"Mean Benchmark Table ({selected_agents} Agents)")
    st.dataframe(agg, width="stretch", hide_index=True)


def render_analytics_page(sim_state: SimulationState) -> None:
    """PAGE 6: Render simulation timeline analytics and comparison charts."""
    st.title("Analytics & Performance Metrics")
    st.caption("Burned area over time, fire spread, containment time, and strategy comparison")

    history_df = pd.DataFrame(sim_state.history)
    if history_df.empty:
        st.info("No simulation steps recorded yet.")
        return

    col1, col2 = st.columns(2)
    with col1:
        fig_burned = go.Figure()
        fig_burned.add_trace(
            go.Scatter(
                x=history_df["elapsed_minutes"],
                y=history_df["burned_area_km2"],
                mode="lines+markers",
                name="Burned Area (km²)",
                line=dict(color="#F97316", width=2.5),
            )
        )
        fig_burned.update_layout(
            title="Burned Area Over Time",
            xaxis_title="Elapsed Time (min)",
            yaxis_title="Burned Area (km²)",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig_burned, width="stretch")

    with col2:
        fig_active = go.Figure()
        fig_active.add_trace(
            go.Scatter(
                x=history_df["elapsed_minutes"],
                y=history_df["burning_cells"],
                mode="lines+markers",
                name="Burning Cells",
                line=dict(color="#EF4444", width=2.5),
            )
        )
        fig_active.update_layout(
            title="Active Fire Cells Over Time",
            xaxis_title="Elapsed Time (min)",
            yaxis_title="Active Burning Cells",
            template="plotly_dark",
            height=360,
        )
        st.plotly_chart(fig_active, width="stretch")

    st.subheader("Simulation Step Log")
    st.dataframe(history_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Baseline vs. Optimised Comparison")
    comp = st.session_state.get("last_comparison")
    if comp is None:
        st.info("Run a comparison on **5. Resource Optimisation** to display strategy charts here.")
    else:
        base_m = comp["baseline"]["metrics"]
        opt_m = comp["optimised"]["metrics"]
        st.dataframe(pd.DataFrame([base_m.to_dict(), opt_m.to_dict()]), width="stretch", hide_index=True)
