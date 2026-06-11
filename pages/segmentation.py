"""
pages/segmentation.py
---------------------
Customer Segmentation page: 2D/3D cluster plots, cluster stats,
business interpretation, and segment distribution.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import (
    get_data, sidebar_filters, load_model, SEG_MODEL_PATH,
    assign_segment_labels, SEGMENT_COLORS, SEGMENT_ICONS,
    df_to_csv_bytes, generate_pdf_report,
)
from utils.visualization import cluster_2d, scatter_3d, treemap_segments, PALETTE


# ---------------------------------------------------------------------------
# Business interpretation text for each segment
# ---------------------------------------------------------------------------
SEGMENT_INTERPRETATION = {
    "Premium Customers": (
        "High income, high spending, and frequent purchases. "
        "These are your most valuable customers — focus on loyalty programmes, "
        "early access offers, and personalised premium experiences."
    ),
    "High Value Customers": (
        "Above-average income and moderate-to-high spending. "
        "Nurture this group with targeted promotions and upsell campaigns "
        "to convert them into Premium Customers."
    ),
    "Regular Customers": (
        "Middle-income customers with steady purchase behaviour. "
        "Maintain engagement through consistent communication and "
        "moderate discount incentives to grow their share of wallet."
    ),
    "Budget Customers": (
        "Price-sensitive customers with lower spending scores. "
        "Respond well to cashback deals, seasonal discounts, and "
        "bundle offers. High volume, lower margins."
    ),
    "Potential Customers": (
        "Young or new customers with varying income levels but "
        "showing growth signals. Invest in onboarding campaigns, "
        "referral rewards, and educational content to build loyalty."
    ),
}


def show():
    """Render the Segmentation page."""
    st.markdown("<div class='page-title'>🎯 Customer Segmentation</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>KMeans clustering reveals 5 distinct customer groups "
        "to guide targeted marketing strategies</div>",
        unsafe_allow_html=True,
    )

    # ── Load data & model ──
    df_raw = get_data()
    df = sidebar_filters(df_raw)

    seg_bundle = load_model(SEG_MODEL_PATH)
    if seg_bundle is None:
        st.error("Segmentation model not found. Please restart the app to retrain.")
        return

    kmeans = seg_bundle["model"]
    scaler = seg_bundle["scaler"]
    seg_features = seg_bundle["features"]

    available = [f for f in seg_features if f in df.columns]
    X = df[available].fillna(df[available].median())
    X_scaled = scaler.transform(X)

    df = df.copy()
    df["Cluster"] = kmeans.predict(X_scaled)
    df["Segment"] = assign_segment_labels(df["Cluster"])

    if df.empty:
        st.warning("No data available after filtering.")
        return

    # ── Segment KPI strip ──
    st.markdown("### 📌 Segment Overview")
    seg_counts = df["Segment"].value_counts()
    cols = st.columns(len(seg_counts))
    for col, (seg, cnt) in zip(cols, seg_counts.items()):
        icon = SEGMENT_ICONS.get(seg, "👤")
        color = SEGMENT_COLORS.get(seg, "#6C63FF")
        pct = cnt / len(df) * 100
        col.markdown(
            f"<div class='kpi-card' style='border-color:{color}40;'>"
            f"<div style='font-size:1.6rem'>{icon}</div>"
            f"<div class='kpi-label'>{seg}</div>"
            f"<div class='kpi-value' style='font-size:1.5rem;color:{color}'>{cnt}</div>"
            f"<div class='kpi-delta'>{pct:.1f}% of total</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2D & 3D plots ──
    tabs = st.tabs(["🗺️ 2D Cluster Plot", "🌐 3D Cluster Plot", "📊 Cluster Stats", "💼 Business Interpretation"])

    with tabs[0]:
        st.markdown("#### PCA-reduced 2D View")
        fig_2d = cluster_2d(df)
        st.plotly_chart(fig_2d, use_container_width=True)
        st.caption(
            "Principal Component Analysis reduces dimensionality to 2D while "
            "preserving variance. Each colour represents a distinct customer segment."
        )

    with tabs[1]:
        st.markdown("#### 3D Cluster Plot (Income × Spending × Age)")
        fig_3d = scatter_3d(df, "Segment")
        st.plotly_chart(fig_3d, use_container_width=True)
        st.caption("Rotate the chart to explore cluster separation in 3D space.")

    with tabs[2]:
        st.markdown("#### Cluster Summary Statistics")

        numeric_cols = [
            "Age", "Annual_Income", "Spending_Score",
            "Purchase_Frequency", "Previous_Purchase_Amount",
            "Online_Visits", "Satisfaction_Score",
        ]
        available_num = [c for c in numeric_cols if c in df.columns]

        cluster_stats = (
            df.groupby("Segment")[available_num]
            .agg(["mean", "median", "std"])
            .round(2)
        )
        cluster_stats.columns = ["_".join(c) for c in cluster_stats.columns]
        st.dataframe(cluster_stats, use_container_width=True)

        st.markdown("#### Customer Distribution per Segment")
        dist = df["Segment"].value_counts().reset_index()
        dist.columns = ["Segment", "Count"]
        dist["Percentage"] = (dist["Count"] / len(df) * 100).round(2)

        fig_dist = px.bar(
            dist, x="Segment", y="Count", color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            text="Percentage",
            title="Customer Count by Segment",
        )
        fig_dist.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_dist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"), showlegend=False,
        )
        st.plotly_chart(fig_dist, use_container_width=True)

        # Average metrics per segment
        st.markdown("#### Average Metrics per Segment")
        avg_metrics = df.groupby("Segment")[available_num].mean().round(2).reset_index()
        fig_radar_data = avg_metrics.set_index("Segment")

        # Normalise to 0-1 for radar
        norm = (fig_radar_data - fig_radar_data.min()) / (
            fig_radar_data.max() - fig_radar_data.min() + 1e-9
        )
        # Convert hex colour to rgba string for fillcolor
        def hex_to_rgba(hex_color: str, alpha: float = 0.15) -> str:
            hex_color = hex_color.lstrip("#")
            r = int(hex_color[0:2], 16)
            g = int(hex_color[2:4], 16)
            b = int(hex_color[4:6], 16)
            return f"rgba({r},{g},{b},{alpha})"

        fig_radar = go.Figure()
        for seg in norm.index:
            color = SEGMENT_COLORS.get(seg, "#6C63FF")
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=norm.loc[seg].values.tolist() + [norm.loc[seg].values[0]],
                    theta=norm.columns.tolist() + [norm.columns[0]],
                    fill="toself",
                    name=seg,
                    line=dict(color=color),
                    fillcolor=hex_to_rgba(color, 0.15),
                )
            )
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(255,255,255,0.03)",
                radialaxis=dict(visible=True, range=[0, 1], color="#94A3B8"),
                angularaxis=dict(color="#94A3B8"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            title="Segment Radar Chart (normalised)",
            legend=dict(bgcolor="rgba(255,255,255,0.05)"),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

        # Treemap
        st.plotly_chart(treemap_segments(df), use_container_width=True)

    with tabs[3]:
        st.markdown("#### 💼 Business Interpretation")
        for seg, desc in SEGMENT_INTERPRETATION.items():
            icon = SEGMENT_ICONS.get(seg, "👤")
            color = SEGMENT_COLORS.get(seg, "#6C63FF")
            cnt = seg_counts.get(seg, 0)
            st.markdown(
                f"<div class='glass-card' style='border-color:{color}50;'>"
                f"<div style='display:flex;align-items:center;gap:0.75rem;margin-bottom:0.5rem'>"
                f"<span style='font-size:2rem'>{icon}</span>"
                f"<div>"
                f"<span style='font-weight:700;color:{color};font-size:1.05rem'>{seg}</span>"
                f"<span style='color:#94A3B8;font-size:0.82rem;margin-left:0.75rem'>"
                f"({cnt} customers)</span>"
                f"</div></div>"
                f"<p style='color:#CBD5E1;margin:0'>{desc}</p>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Export ──
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "📄 Download Segmented Data (CSV)",
            data=df_to_csv_bytes(df),
            file_name="segmented_customers.csv",
            mime="text/csv",
        )
    with col2:
        pdf_bytes = generate_pdf_report(df, "Customer Segmentation Report")
        st.download_button(
            "📑 Download PDF Report",
            data=pdf_bytes,
            file_name="segmentation_report.pdf",
            mime="application/pdf",
        )
