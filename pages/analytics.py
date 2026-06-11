"""
pages/analytics.py
------------------
Deep-dive analytics: distributions, correlations, multi-chart exploration,
and downloadable reports.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import get_data, sidebar_filters, df_to_csv_bytes, generate_pdf_report
from utils.visualization import (
    age_distribution, gender_distribution, income_distribution,
    spending_distribution, occupation_analysis, correlation_heatmap,
    monthly_spending_line, membership_pie, spending_by_membership,
    income_by_occupation_box, income_vs_spending_scatter,
    treemap_segments, sunburst_chart, city_bar_chart, PALETTE,
)


def show():
    """Render the Analytics page."""
    st.markdown("<div class='page-title'>📈 Customer Analytics</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Explore distributions, trends, correlations, "
        "and behaviour patterns across your customer base</div>",
        unsafe_allow_html=True,
    )

    df_raw = get_data()
    df = sidebar_filters(df_raw)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # ── Tabs ──
    tabs = st.tabs([
        "📊 Distributions",
        "🔗 Correlations",
        "📉 Trends",
        "🗂️ Categorical",
        "🌐 Advanced",
    ])

    # ────────────────────────────────────────────────────────────────────
    # Tab 1 – Distributions
    # ────────────────────────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("#### Age & Spending Distributions")
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(age_distribution(df), use_container_width=True)
        with c2:
            st.plotly_chart(spending_distribution(df), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(gender_distribution(df), use_container_width=True)
        with c4:
            st.plotly_chart(income_distribution(df), use_container_width=True)

        # Annual income histogram
        st.markdown("#### Annual Income Histogram")
        fig_inc = px.histogram(
            df, x="Annual_Income", nbins=25,
            title="Annual Income Distribution",
            color_discrete_sequence=[PALETTE[2]],
            marginal="box",
        )
        fig_inc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_inc, use_container_width=True)

    # ────────────────────────────────────────────────────────────────────
    # Tab 2 – Correlations
    # ────────────────────────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("#### Feature Correlation Heatmap")
        st.plotly_chart(correlation_heatmap(df), use_container_width=True)

        st.markdown("#### Income vs Spending (Scatter)")
        fig_sc = income_vs_spending_scatter(df, "Membership_Type")
        st.plotly_chart(fig_sc, use_container_width=True)

        # Pair-wise scatter matrix
        st.markdown("#### Scatter Matrix")
        pair_cols = ["Age", "Annual_Income", "Spending_Score", "Purchase_Frequency", "Satisfaction_Score"]
        available = [c for c in pair_cols if c in df.columns]
        fig_pair = px.scatter_matrix(
            df, dimensions=available, color="Gender",
            color_discrete_sequence=[PALETTE[0], PALETTE[3]],
            title="Scatter Matrix",
            opacity=0.6,
        )
        fig_pair.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_pair, use_container_width=True)

    # ────────────────────────────────────────────────────────────────────
    # Tab 3 – Trends
    # ────────────────────────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("#### Spending Score by Age Group (Line)")
        st.plotly_chart(monthly_spending_line(df), use_container_width=True)

        # Online visits vs purchase frequency
        st.markdown("#### Online Visits vs Purchase Frequency")
        fig_line2 = px.scatter(
            df, x="Online_Visits", y="Purchase_Frequency",
            color="Membership_Type",
            title="Online Visits vs Purchase Frequency",
            color_discrete_sequence=PALETTE,
            opacity=0.75,
        )
        fig_line2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_line2, use_container_width=True)

        # Satisfaction score distribution by gender
        st.markdown("#### Satisfaction Score by Gender")
        fig_vio = px.violin(
            df, x="Gender", y="Satisfaction_Score", color="Gender",
            box=True, points="all",
            title="Satisfaction Score Distribution by Gender",
            color_discrete_sequence=[PALETTE[0], PALETTE[3]],
        )
        fig_vio.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_vio, use_container_width=True)

    # ────────────────────────────────────────────────────────────────────
    # Tab 4 – Categorical
    # ────────────────────────────────────────────────────────────────────
    with tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(occupation_analysis(df), use_container_width=True)
        with c2:
            st.plotly_chart(city_bar_chart(df), use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(spending_by_membership(df), use_container_width=True)
        with c4:
            st.plotly_chart(income_by_occupation_box(df), use_container_width=True)

        # Grouped bar: avg spending by occupation & gender
        st.markdown("#### Spending Score by Occupation & Gender")
        occ_gen = (
            df.groupby(["Occupation", "Gender"])["Spending_Score"]
            .mean()
            .reset_index()
        )
        fig_grp = px.bar(
            occ_gen, x="Occupation", y="Spending_Score", color="Gender",
            barmode="group", title="Avg Spending Score – Occupation × Gender",
            color_discrete_sequence=[PALETTE[0], PALETTE[3]],
        )
        fig_grp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            xaxis_tickangle=30,
        )
        st.plotly_chart(fig_grp, use_container_width=True)

    # ────────────────────────────────────────────────────────────────────
    # Tab 5 – Advanced
    # ────────────────────────────────────────────────────────────────────
    with tabs[4]:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(membership_pie(df), use_container_width=True)
        with c2:
            # Purchase amount distribution
            fig_pa = px.histogram(
                df, x="Previous_Purchase_Amount", nbins=25,
                title="Previous Purchase Amount Distribution",
                color_discrete_sequence=[PALETTE[4]],
                marginal="rug",
            )
            fig_pa.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
            )
            st.plotly_chart(fig_pa, use_container_width=True)

        st.plotly_chart(sunburst_chart(df), use_container_width=True)

        # Parallel coordinates plot
        st.markdown("#### Parallel Coordinates")
        par_cols = ["Age", "Annual_Income", "Spending_Score", "Purchase_Frequency", "Satisfaction_Score"]
        available = [c for c in par_cols if c in df.columns]
        fig_par = px.parallel_coordinates(
            df, dimensions=available,
            color="Spending_Score",
            color_continuous_scale=px.colors.sequential.Viridis,
            title="Parallel Coordinates – Customer Attributes",
        )
        fig_par.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_par, use_container_width=True)

    # ── Downloads ──
    st.markdown("---")
    st.markdown("### 📥 Download Analytics Report")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "📄 Export Filtered Data (CSV)",
            data=df_to_csv_bytes(df),
            file_name="analytics_export.csv",
            mime="text/csv",
        )
    with col2:
        pdf_bytes = generate_pdf_report(df, "Customer Analytics Report")
        st.download_button(
            "📑 Export PDF Report",
            data=pdf_bytes,
            file_name="analytics_report.pdf",
            mime="application/pdf",
        )
