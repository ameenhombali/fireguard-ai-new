"""PAGE 3: FIRE PREDICTION dashboard view — real Phase 4 NASA VIIRS 2025 risk map."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.prediction import (
    RISK_MAP_2025_PATH,
    load_saved_evaluation,
)

MONTHLY_CSV_PATH = Path("data/processed/viirs_monthly_counts.csv")


def render_prediction_page() -> None:
    """Render the real Phase 4 satellite hotspot risk map, metrics, and feature importance."""
    st.title("Wildfire Hotspot Risk Prediction (2025 Holdout)")
    st.caption("NASA VIIRS NOAA-20 · `0.25° × 0.25°` monthly spatiotemporal baseline model")

    st.warning(
        "Scientific Distinction: This model predicts **satellite-detected vegetation-fire hotspot "
        "occurrence** (`type == 0`, `confidence in {'n', 'h'}`) — NOT confirmed ground wildfire "
        "ignitions. Weather, fuel moisture, vegetation class, and terrain/DEM data are not yet included."
    )

    eval_data = load_saved_evaluation()
    if eval_data is None or not RISK_MAP_2025_PATH.exists():
        st.info(
            "Model artifacts not found in `data/processed/`. "
            "Run `python -m modules.prediction` to train and evaluate the baseline model."
        )
        return

    risk_df = pd.read_csv(RISK_MAP_2025_PATH)
    tuned_thresh = float(eval_data["validation_2024_selected_threshold"])

    # Assign human-readable risk tiers based on mean predicted monthly probability
    def _tier(p: float) -> str:
        if p >= 0.70:
            return "High"
        if p >= tuned_thresh:
            return "Medium"
        return "Low"

    risk_df["risk_tier"] = risk_df["predicted_mean_prob"].apply(_tier)

    # Interactive filters (risk tier, latitude, longitude)
    with st.expander("Filter Risk Map & Locations", expanded=True):
        f1, f2, f3 = st.columns(3)
        with f1:
            selected_tiers = st.multiselect(
                "Risk Level",
                options=["High", "Medium", "Low"],
                default=["High", "Medium", "Low"],
            )
        with f2:
            lat_min_val, lat_max_val = float(risk_df["lat_bin"].min()), float(risk_df["lat_bin"].max())
            lat_range = st.slider(
                "Latitude Range (°N)",
                min_value=lat_min_val,
                max_value=lat_max_val,
                value=(lat_min_val, lat_max_val),
                step=0.25,
            )
        with f3:
            lon_min_val, lon_max_val = float(risk_df["lon_bin"].min()), float(risk_df["lon_bin"].max())
            lon_range = st.slider(
                "Longitude Range (°E)",
                min_value=lon_min_val,
                max_value=lon_max_val,
                value=(lon_min_val, lon_max_val),
                step=0.25,
            )

    filtered = risk_df[
        risk_df["risk_tier"].isin(selected_tiers)
        & risk_df["lat_bin"].between(lat_range[0], lat_range[1])
        & risk_df["lon_bin"].between(lon_range[0], lon_range[1])
    ].copy()

    # Key real metrics strip
    m05 = eval_data["test_2025_metrics_threshold_0_5"]
    mt = eval_data["test_2025_metrics_val_tuned_threshold"]
    mp = eval_data["persistence_baseline_2025_metrics"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("2025 Test PR-AUC", f"{m05['pr_auc']:.4f}", f"vs {mp['pr_auc']:.4f} persistence")
    k2.metric("2025 Test ROC-AUC", f"{m05['roc_auc']:.4f}", f"vs {mp['roc_auc']:.4f} persistence")
    k3.metric("F1 (Val-Tuned Thresh)", f"{mt['f1_score']:.4f}", f"thresh = {tuned_thresh:.4f}")
    k4.metric("Filtered Grid Cells", f"{len(filtered):,}", f"of {len(risk_df):,} active cells")

    # Offline-safe scatter map (no external tile CDN required)
    left, right = st.columns([1.45, 1.05])
    with left:
        fig_map = go.Figure(
            data=go.Scatter(
                x=filtered["lon_bin"],
                y=filtered["lat_bin"],
                mode="markers",
                marker=dict(
                    size=5,
                    color=filtered["predicted_mean_prob"],
                    colorscale="Inferno",
                    cmin=0.0,
                    cmax=1.0,
                    colorbar=dict(title="Mean Prob"),
                ),
                customdata=filtered[
                    ["observed_months_with_hotspot", "observed_total_detections", "risk_tier"]
                ].values,
                hovertemplate=(
                    "Lat: %{y:.2f}°N, Lon: %{x:.2f}°E<br>"
                    "Predicted Mean Prob: %{marker.color:.3f}<br>"
                    "Tier: %{customdata[2]}<br>"
                    "Observed Active Months (2025): %{customdata[0]}<br>"
                    "Observed Detections (2025): %{customdata[1]}<extra></extra>"
                ),
            )
        )
        fig_map.update_layout(
            title="2025 Predicted Mean Hotspot Risk Map (0.25° × 0.25°, Offline Render)",
            xaxis_title="Longitude (°E)",
            yaxis_title="Latitude (°N)",
            yaxis=dict(scaleanchor="x"),
            template="plotly_dark",
            height=500,
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_map, width="stretch")

    with right:
        st.subheader("Feature Importance (PR-AUC Drop)")
        fi = eval_data["permutation_importance_pr_auc_2025"]
        fi_df = pd.DataFrame(
            [{"Feature": k, "Mean PR-AUC Drop": v} for k, v in fi.items()]
        ).sort_values("Mean PR-AUC Drop", ascending=True)
        fig_fi = go.Figure(
            data=go.Bar(
                x=fi_df["Mean PR-AUC Drop"],
                y=fi_df["Feature"],
                orientation="h",
                marker_color="#F97316",
            )
        )
        fig_fi.update_layout(
            title="Permutation Importance (2025 Test)",
            xaxis_title="PR-AUC Drop When Shuffled",
            template="plotly_dark",
            height=330,
            margin=dict(l=20, r=20, t=45, b=40),
        )
        st.plotly_chart(fig_fi, width="stretch")

        st.caption(
            "Note: Historical count & seasonal features dominate because weather, fuel, "
            "and terrain/DEM datasets are not yet connected."
        )

    st.divider()
    st.subheader("Model Evaluation Metrics (2025 Temporal Holdout)")
    metrics_rows = [
        {
            "Model": "Persistence Baseline",
            "Threshold": mp["threshold"],
            "Precision": mp["precision"],
            "Recall": mp["recall"],
            "F1-Score": mp["f1_score"],
            "PR-AUC": mp["pr_auc"],
            "ROC-AUC": mp["roc_auc"],
            "Brier": mp["brier_score"],
        },
        {
            "Model": "HGB Classifier (Default)",
            "Threshold": m05["threshold"],
            "Precision": m05["precision"],
            "Recall": m05["recall"],
            "F1-Score": m05["f1_score"],
            "PR-AUC": m05["pr_auc"],
            "ROC-AUC": m05["roc_auc"],
            "Brier": m05["brier_score"],
        },
        {
            "Model": "HGB Classifier (2024-Val Tuned)",
            "Threshold": mt["threshold"],
            "Precision": mt["precision"],
            "Recall": mt["recall"],
            "F1-Score": mt["f1_score"],
            "PR-AUC": mt["pr_auc"],
            "ROC-AUC": mt["roc_auc"],
            "Brier": mt["brier_score"],
        },
    ]
    st.dataframe(pd.DataFrame(metrics_rows), width="stretch", hide_index=True)

    c_hi, c_lo = st.columns(2)
    with c_hi:
        st.subheader("Top 10 Highest-Risk Cells (Filtered)")
        st.dataframe(
            filtered.sort_values("predicted_mean_prob", ascending=False).head(10),
            width="stretch",
            hide_index=True,
        )
    with c_lo:
        st.subheader("Top 10 Lowest-Risk Cells (Filtered)")
        st.dataframe(
            filtered.sort_values("predicted_mean_prob", ascending=True).head(10),
            width="stretch",
            hide_index=True,
        )

    if MONTHLY_CSV_PATH.exists():
        st.divider()
        st.subheader("Historical Monthly Hotspot Context (Date Filter)")
        mdf = pd.read_csv(MONTHLY_CSV_PATH)
        years = sorted(mdf["year"].unique().tolist())
        sel_years = st.multiselect("Select Years", options=years, default=years)
        msub = mdf[mdf["year"].isin(sel_years)]
        fig_t = go.Figure(
            data=go.Scatter(
                x=msub["year_month"],
                y=msub["detections"],
                mode="lines+markers",
                line=dict(color="#EF4444", width=2),
            )
        )
        fig_t.update_layout(
            title="Filtered Monthly VIIRS Hotspot Detections",
            xaxis_title="Year-Month",
            yaxis_title="Detections",
            template="plotly_dark",
            height=300,
        )
        st.plotly_chart(fig_t, width="stretch")
