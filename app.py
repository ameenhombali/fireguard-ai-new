"""FIREGUARD AI — Main Streamlit Application Entry Point.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from dashboard.agents_view import render_agents_page
from dashboard.analytics import render_analytics_page, render_optimization_page
from dashboard.overview import render_overview_page
from dashboard.prediction_view import render_prediction_page
from dashboard.simulation_view import render_simulation_page
from modules.agents import create_default_fleet
from modules.fire_simulation import CELL_SIZE_METERS, GRID_SIZE, STEP_MINUTES, create_empty_simulation

st.set_page_config(
    page_title="FIREGUARD AI — Mission 01",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark command-center polish (100% offline CSS, no external fonts/CDNs)
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        [data-testid="stMetric"] {
            background-color: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 10px;
            padding: 0.75rem 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state() -> None:
    if "sim_state" not in st.session_state:
        st.session_state["sim_state"] = create_empty_simulation(seed=42)
    if "agents" not in st.session_state:
        st.session_state["agents"] = create_default_fleet()
    if "sim_running" not in st.session_state:
        st.session_state["sim_running"] = False


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.markdown("## FIREGUARD AI")
        st.caption("MISSION 01 — THE FIRELINE")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "1. Overview",
                "2. Fire Simulation",
                "3. Fire Prediction",
                "4. Autonomous Firefighting",
                "5. Resource Optimisation",
                "6. Analytics",
            ],
            index=0,
        )

        st.divider()
        st.caption(
            f"Grid: `{GRID_SIZE}×{GRID_SIZE}` · `{CELL_SIZE_METERS}m` cell · `{STEP_MINUTES}min` step"
        )
        st.caption("Mode: Offline Local Execution")
        st.divider()
        st.markdown(
            """
            <a href="https://github.com/ameenhombali/fireguard-ai-new"
               target="_blank" rel="noopener noreferrer"
               style="display:inline-flex;align-items:center;gap:8px;color:#E2E8F0;
                      text-decoration:none;font-size:0.9rem;font-weight:500;">
                <svg height="18" width="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38
                    0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13
                    -.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66
                    .07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15
                    -.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09
                    2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82
                    2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01
                    2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
                </svg>
                <span>View on GitHub</span>
            </a>
            """,
            unsafe_allow_html=True,
        )

    sim_state = st.session_state["sim_state"]
    agents = st.session_state["agents"]

    if page == "1. Overview":
        render_overview_page(sim_state, agents)
    elif page == "2. Fire Simulation":
        render_simulation_page(sim_state)
    elif page == "3. Fire Prediction":
        render_prediction_page()
    elif page == "4. Autonomous Firefighting":
        render_agents_page(agents)
    elif page == "5. Resource Optimisation":
        render_optimization_page()
    elif page == "6. Analytics":
        render_analytics_page(sim_state)


if __name__ == "__main__":
    main()
