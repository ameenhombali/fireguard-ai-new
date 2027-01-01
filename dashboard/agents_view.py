"""PAGE 4: AUTONOMOUS FIREFIGHTING dashboard view."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.agents import (
    assign_targets_baseline,
    assign_targets_coordinated,
    create_default_fleet,
    execute_agent_actions,
)
from modules.fire_simulation import (
    GRID_SIZE,
    SCENARIO_PRESETS,
    create_scenario_simulation,
    step_simulation,
)

STATE_COLORSCALE = [
    [0.00, "#1E293B"],  # 0: Unburned
    [0.25, "#EF4444"],  # 1: Burning
    [0.50, "#52525B"],  # 2: Burned
    [0.75, "#06B6D4"],  # 3: Suppressed
    [1.00, "#0F172A"],  # 4: Non-burnable
]


def _build_agent_overlay_figure(sim_state, agents: list) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=sim_state.grid,
            colorscale=STATE_COLORSCALE,
            zmin=0,
            zmax=4,
            showscale=False,
            hovertemplate="Row: %{y}<br>Col: %{x}<br>State: %{z}<extra></extra>",
        )
    )

    for agent in agents:
        if len(agent.path_history) > 1:
            p_rows = [p[0] for p in agent.path_history]
            p_cols = [p[1] for p in agent.path_history]
            fig.add_trace(
                go.Scatter(
                    x=p_cols,
                    y=p_rows,
                    mode="lines",
                    name=f"{agent.agent_id} path",
                    line=dict(width=2, dash="dot"),
                    showlegend=False,
                )
            )
        if agent.target is not None:
            fig.add_trace(
                go.Scatter(
                    x=[agent.target[1]],
                    y=[agent.target[0]],
                    mode="markers",
                    marker=dict(size=10, symbol="x", color="#F59E0B"),
                    showlegend=False,
                    hovertemplate=f"{agent.agent_id} target: (%{{y}}, %{{x}})<extra></extra>",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=[agent.position[1]],
                y=[agent.position[0]],
                mode="markers+text",
                text=[agent.agent_id],
                textposition="top center",
                marker=dict(size=13, color="#22D3EE", line=dict(width=1.5, color="#FFFFFF")),
                showlegend=False,
                hovertemplate=(
                    f"<b>{agent.agent_id}</b><br>"
                    f"Status: {agent.status}<br>"
                    f"Water: {agent.remaining_resources:.1f}/{agent.max_resources:.0f}<br>"
                    "Row: %{y}, Col: %{x}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title="Live Autonomous Fleet Positions, Paths & Targets (64 × 64 Grid)",
        xaxis=dict(title="Column (100 m / cell)", range=[-0.5, GRID_SIZE - 0.5]),
        yaxis=dict(title="Row (100 m / cell)", range=[GRID_SIZE - 0.5, -0.5], scaleanchor="x"),
        height=520,
        template="plotly_dark",
        margin=dict(l=40, r=20, t=55, b=40),
    )
    return fig


def render_agents_page(agents: list) -> None:
    """Render live autonomous firefighting controls, overlay map, resources, and logs."""
    st.title("Autonomous Firefighting")
    st.caption("Dynamic target prioritisation, deconfliction, movement paths, and suppression activity")

    sim_state = st.session_state["sim_state"]
    if "suppression_log" not in st.session_state:
        st.session_state["suppression_log"] = []

    c1, c2, c3, c4 = st.columns([2, 1.2, 1, 1])
    with c1:
        scenario = st.selectbox("Scenario", options=list(SCENARIO_PRESETS.keys()), index=0, key="agent_scenario")
    with c2:
        strategy = st.selectbox("Coordination Strategy", options=["optimised", "baseline"], index=0, key="agent_strategy")
    with c3:
        if st.button("Reset Fleet & Fire", width="stretch"):
            st.session_state["sim_state"] = create_scenario_simulation(scenario, seed=42)
            st.session_state["agents"] = create_default_fleet()
            st.session_state["suppression_log"] = []
            st.rerun()
    with c4:
        if st.button("Step (+10 min)", width="stretch"):
            if sim_state.burning_cells == 0 and sim_state.step == 0:
                sim_state = create_scenario_simulation(scenario, seed=42)
                st.session_state["sim_state"] = sim_state
            assign_fn = assign_targets_coordinated if strategy == "optimised" else assign_targets_baseline
            assign_fn(agents, sim_state)
            logs = execute_agent_actions(agents, sim_state)
            st.session_state["suppression_log"].extend(logs)
            if sim_state.burning_cells > 0:
                step_simulation(sim_state)
            st.rerun()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Burning Cells", sim_state.burning_cells)
    m2.metric("Suppressed Cells", sim_state.suppressed_cells)
    m3.metric("Burned Area (km²)", f"{sim_state.burned_area_km2:.2f}")
    m4.metric("Total Water Remaining", f"{sum(a.remaining_resources for a in agents):.0f} / {sum(a.max_resources for a in agents):.0f}")

    left, right = st.columns([1.45, 1.15])
    with left:
        fig = _build_agent_overlay_figure(sim_state, agents)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Fleet Status")
        rows = [
            {
                "ID": a.agent_id,
                "Pos": f"({a.position[0]}, {a.position[1]})",
                "Target": f"({a.target[0]}, {a.target[1]})" if a.target else "None",
                "Status": a.status.capitalize(),
                "Water": f"{a.remaining_resources:.0f}/{a.max_resources:.0f}",
                "Suppressed": a.cells_suppressed,
                "Dist (cells)": round(a.distance_traveled_cells, 1),
            }
            for a in agents
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.subheader("Recent Suppression Activity")
        log_entries = st.session_state["suppression_log"]
        if log_entries:
            st.dataframe(pd.DataFrame(log_entries[-12:]), width="stretch", hide_index=True)
        else:
            st.info("Click **Step (+10 min)** to dispatch the fleet and record suppression activity.")
