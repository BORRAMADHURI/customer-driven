"""
pages/dashboard.py
------------------
Main Dashboard page: KPI cards, recent customers table, and interactive filters.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import (
    get_data, sidebar_filters, format_currency, format_number,
    df_to_csv_bytes, df_to_excel_bytes, generate_pdf_report,
    load_model, PRED_MODEL_PATH, SEG_MODEL_PATH,
    assign_segment_labels, SEGMENT_COLORS,
)
from utils.visualization import (
    income_vs_spending_scatter, membership_pie, gauge_chart,
    PALETTE,
)


# ---------------------------------------------------------------------------
# KPI card HTML
# ---------------------------------------------------------------------------

def _kpi_card(icon: str, label: str, value: str, delta: str = "") -> str:
    delta_html = f"<div class='kpi-delta'>{delta}</div>" if delta else ""
    return (
        f"<div class='kpi-card'>"
        f"<div style='font-size:1.8rem'>{icon}</div>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"{delta_html}"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def show():
    """Render the Dashboard page."""
    # ── Title ──
    st.markdown("<div class='page-title'>📊 Customer Dashboard</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Real-time overview of your customer base, "
        "revenue, and predictive KPIs</div>",
        unsafe_allow_html=True,
    )

    # ── Load data ──
    df_raw = get_data()

    # ── Sidebar filters ──
    df = sidebar_filters(df_raw)

    if df.empty:
        st.warning("No customers match the selected filters. Please adjust the filters.")
        return

    # ── Attach segment labels ──
    seg_bundle = load_model(SEG_MODEL_PATH)
    if seg_bundle:
        seg_features = seg_bundle["features"]
        seg_scaler = seg_bundle["scaler"]
        kmeans = seg_bundle["model"]
        available = [f for f in seg_features if f in df.columns]
        X = df[available].fillna(df[available].median())
        X_scaled = seg_scaler.transform(X)
        df = df.copy()
        df["Cluster"] = kmeans.predict(X_scaled)
        df["Segment"] = assign_segment_labels(df["Cluster"])
    else:
        df = df.copy()
        df["Segment"] = "Unknown"

    # ── Load prediction model accuracy ──
    pred_bundle = load_model(PRED_MODEL_PATH)
    pred_accuracy = pred_bundle["accuracy"] * 100 if pred_bundle else 0.0

    # ── Compute KPIs ──
    total_customers = len(df)
    avg_income = df["Annual_Income"].mean()
    avg_spending = df["Spending_Score"].mean()
    total_revenue = df["Previous_Purchase_Amount"].sum()
    avg_satisfaction = df["Satisfaction_Score"].mean()

    # ── KPI cards row ──
    st.markdown("### 📌 Key Performance Indicators")
    cols = st.columns(5)
    kpis = [
        ("👥", "Total Customers",     format_number(total_customers),   ""),
        ("💰", "Avg. Annual Income",  format_currency(avg_income),       ""),
        ("🛒", "Avg. Spending Score", f"{avg_spending:.1f} / 100",        ""),
        ("📦", "Total Revenue",       format_currency(total_revenue),     ""),
        ("🎯", "Prediction Accuracy", f"{pred_accuracy:.1f}%",           ""),
    ]
    for col, (icon, label, value, delta) in zip(cols, kpis):
        with col:
            st.markdown(_kpi_card(icon, label, value, delta), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Second row: charts ──
    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 💹 Income vs Spending Score")
        fig = income_vs_spending_scatter(df, color_col="Segment" if "Segment" in df.columns else "Gender")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 🪪 Membership Distribution")
        fig_pie = membership_pie(df)
        st.plotly_chart(fig_pie, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Satisfaction gauge + segment bar ──
    c3, c4 = st.columns([1, 2])

    with c3:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 😊 Avg Satisfaction")
        fig_gauge = gauge_chart(avg_satisfaction, "Satisfaction Score", max_val=5)
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### 🎯 Segment Distribution")
        seg_counts = df["Segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig_bar = px.bar(
            seg_counts, x="Count", y="Segment", orientation="h",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
        )
        fig_bar.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Recent customers table ──
    st.markdown("### 👥 Recent Customers")
    display_cols = [
        "CustomerID", "Gender", "Age", "City", "Occupation",
        "Annual_Income", "Spending_Score", "Membership_Type",
        "Satisfaction_Score", "Segment",
    ]
    available_cols = [c for c in display_cols if c in df.columns]
    recent = df[available_cols].head(20)

    # Colour the Segment column
    def highlight_segment(val):
        color_map = {
            "Premium Customers":    "rgba(108,99,255,0.25)",
            "High Value Customers": "rgba(59,130,246,0.25)",
            "Regular Customers":    "rgba(16,185,129,0.25)",
            "Budget Customers":     "rgba(245,158,11,0.25)",
            "Potential Customers":  "rgba(236,72,153,0.25)",
        }
        bg = color_map.get(val, "transparent")
        return f"background-color: {bg}"

    if "Segment" in recent.columns:
        try:
            # pandas >= 2.1 uses .map instead of .applymap for element-wise styling
            styled = recent.style.map(highlight_segment, subset=["Segment"])
        except AttributeError:
            styled = recent.style.applymap(highlight_segment, subset=["Segment"])
        st.dataframe(styled, use_container_width=True, height=420)
    else:
        st.dataframe(recent, use_container_width=True, height=420)

    # ── Download buttons ──
    st.markdown("### 📥 Export Data")
    dcol1, dcol2, dcol3 = st.columns(3)

    with dcol1:
        st.download_button(
            "📄 Download CSV",
            data=df_to_csv_bytes(df),
            file_name="customer_data_filtered.csv",
            mime="text/csv",
        )
    with dcol2:
        st.download_button(
            "📊 Download Excel",
            data=df_to_excel_bytes(df),
            file_name="customer_data_filtered.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with dcol3:
        pdf_bytes = generate_pdf_report(df, "Customer Dashboard Report")
        st.download_button(
            "📑 Download PDF Report",
            data=pdf_bytes,
            file_name="customer_dashboard_report.pdf",
            mime="application/pdf",
        )
