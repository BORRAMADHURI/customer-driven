"""
pages/insights.py
-----------------
AI Insights page: automatically generated business insights displayed
as icon-enhanced cards, backed by real data computations.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import (
    get_data, sidebar_filters, load_model, SEG_MODEL_PATH,
    assign_segment_labels, SEGMENT_COLORS, format_currency,
)
from utils.visualization import PALETTE


# ---------------------------------------------------------------------------
# Insight computation helpers
# ---------------------------------------------------------------------------

def _compute_insights(df: pd.DataFrame) -> list[dict]:
    """
    Derive a list of business insight dicts from the dataframe.
    Each dict has: icon, title, body, category (positive/warning/neutral).
    """
    insights = []

    # ── Segment availability ──
    has_segments = "Segment" in df.columns

    # 1. Highest-spending segment
    if has_segments:
        seg_spend = df.groupby("Segment")["Spending_Score"].mean()
        top_seg = seg_spend.idxmax()
        top_spend = seg_spend.max()
        insights.append({
            "icon": "💎",
            "title": "Highest Spending Segment",
            "body": (
                f"<strong>{top_seg}</strong> leads with an average spending score of "
                f"<strong>{top_spend:.1f}</strong>. Prioritise retention campaigns "
                "and exclusive rewards for this group."
            ),
            "category": "positive",
        })

    # 2. Lowest engagement segment
    if has_segments:
        seg_eng = df.groupby("Segment")[["Online_Visits", "Purchase_Frequency"]].mean().mean(axis=1)
        low_seg = seg_eng.idxmin()
        insights.append({
            "icon": "⚠️",
            "title": "Lowest Engagement Segment",
            "body": (
                f"<strong>{low_seg}</strong> shows the lowest engagement levels. "
                "Consider re-engagement campaigns with personalised incentives "
                "and push notifications."
            ),
            "category": "warning",
        })

    # 3. Average customer lifetime value
    clv = df["Previous_Purchase_Amount"].mean() * df["Purchase_Frequency"].mean()
    insights.append({
        "icon": "📈",
        "title": "Average Customer Value",
        "body": (
            f"The estimated average customer value is "
            f"<strong>{format_currency(clv)}</strong> per customer, "
            "based on historical purchase amounts and frequency."
        ),
        "category": "neutral",
    })

    # 4. Revenue opportunity
    total_revenue = df["Previous_Purchase_Amount"].sum()
    top_20_pct = df.nlargest(int(len(df) * 0.2), "Previous_Purchase_Amount")
    top_20_rev = top_20_pct["Previous_Purchase_Amount"].sum()
    rev_pct = top_20_rev / total_revenue * 100 if total_revenue > 0 else 0
    insights.append({
        "icon": "💰",
        "title": "80/20 Revenue Rule",
        "body": (
            f"The top 20% of customers contribute "
            f"<strong>{rev_pct:.1f}%</strong> of total revenue "
            f"(<strong>{format_currency(top_20_rev)}</strong> out of "
            f"<strong>{format_currency(total_revenue)}</strong>). "
            "Invest disproportionately in retaining these customers."
        ),
        "category": "positive",
    })

    # 5. Customer retention signal
    low_satisfaction = df[df["Satisfaction_Score"] < 3.0]
    at_risk_pct = len(low_satisfaction) / len(df) * 100
    insights.append({
        "icon": "🔴" if at_risk_pct > 20 else "🟡",
        "title": "Customer Retention Risk",
        "body": (
            f"<strong>{len(low_satisfaction)}</strong> customers "
            f"({at_risk_pct:.1f}%) have a satisfaction score below 3.0. "
            "Proactive support outreach and experience improvements could "
            "reduce churn significantly."
        ),
        "category": "warning" if at_risk_pct > 20 else "neutral",
    })

    # 6. Growth opportunity – young high-income customers
    young_high = df[(df["Age"] < 35) & (df["Annual_Income"] > df["Annual_Income"].median())]
    insights.append({
        "icon": "🚀",
        "title": "Growth Opportunity – Young High-Income",
        "body": (
            f"<strong>{len(young_high)}</strong> customers are under 35 with "
            "above-median income. This segment has strong lifetime-value potential. "
            "Introduce referral programmes and digital-first experiences."
        ),
        "category": "positive",
    })

    # 7. Gender income parity
    gender_income = df.groupby("Gender")["Annual_Income"].mean()
    if len(gender_income) >= 2:
        genders = gender_income.index.tolist()
        delta = abs(gender_income.iloc[0] - gender_income.iloc[1])
        insights.append({
            "icon": "⚖️",
            "title": "Income Distribution by Gender",
            "body": (
                f"Average income for <strong>{genders[0]}</strong>: "
                f"<strong>{format_currency(gender_income.iloc[0])}</strong> | "
                f"<strong>{genders[1]}</strong>: "
                f"<strong>{format_currency(gender_income.iloc[1])}</strong>. "
                f"Delta: <strong>{format_currency(delta)}</strong>. "
                "Ensure your product mix and promotions serve both groups."
            ),
            "category": "neutral",
        })

    # 8. Online visits vs purchase conversion
    high_visits_low_purchase = df[
        (df["Online_Visits"] > df["Online_Visits"].median())
        & (df["Purchase_Frequency"] < df["Purchase_Frequency"].median())
    ]
    insights.append({
        "icon": "🛒",
        "title": "High Visits, Low Conversion",
        "body": (
            f"<strong>{len(high_visits_low_purchase)}</strong> customers visit "
            "frequently but purchase rarely — a clear conversion gap. "
            "Deploy on-site personalisation, exit-intent offers, and "
            "cart-abandonment emails to close the gap."
        ),
        "category": "warning",
    })

    # 9. Platinum membership under-representation
    plat_count = (df["Membership_Type"] == "Platinum").sum()
    plat_pct = plat_count / len(df) * 100
    insights.append({
        "icon": "💳",
        "title": "Platinum Membership Penetration",
        "body": (
            f"Only <strong>{plat_count}</strong> customers "
            f"(<strong>{plat_pct:.1f}%</strong>) hold Platinum membership. "
            "Improving upgrade incentives could significantly boost "
            "long-term retention and average order value."
        ),
        "category": "neutral" if plat_pct >= 10 else "warning",
    })

    # 10. Best city for spending
    city_spend = df.groupby("City")["Spending_Score"].mean().sort_values(ascending=False)
    if not city_spend.empty:
        best_city = city_spend.index[0]
        best_score = city_spend.iloc[0]
        insights.append({
            "icon": "🏙️",
            "title": "Top City by Spending Score",
            "body": (
                f"<strong>{best_city}</strong> has the highest average spending score "
                f"of <strong>{best_score:.1f}</strong>. "
                "Consider location-specific campaigns and pop-up events in this market."
            ),
            "category": "positive",
        })

    return insights


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def show():
    """Render the AI Insights page."""
    st.markdown("<div class='page-title'>💡 AI Insights</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Automatically generated business intelligence "
        "derived from your customer data</div>",
        unsafe_allow_html=True,
    )

    df_raw = get_data()
    df = sidebar_filters(df_raw)

    if df.empty:
        st.warning("No data matches the current filters.")
        return

    # Attach segments
    seg_bundle = load_model(SEG_MODEL_PATH)
    if seg_bundle:
        seg_features = seg_bundle["features"]
        scaler = seg_bundle["scaler"]
        kmeans = seg_bundle["model"]
        available = [f for f in seg_features if f in df.columns]
        X = df[available].fillna(df[available].median())
        X_scaled = scaler.transform(X)
        df = df.copy()
        df["Cluster"] = kmeans.predict(X_scaled)
        df["Segment"] = assign_segment_labels(df["Cluster"])

    # ── Summary metrics ──
    st.markdown("### 📊 Quick Stats")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Customers", len(df))
    m2.metric("Avg Income", format_currency(df["Annual_Income"].mean()))
    m3.metric("Avg Satisfaction", f"{df['Satisfaction_Score'].mean():.2f} / 5.0")
    m4.metric("Avg Spending Score", f"{df['Spending_Score'].mean():.1f}")

    st.markdown("---")

    # ── Compute insights ──
    insights = _compute_insights(df)

    st.markdown(f"### 🧠 {len(insights)} Actionable Insights")

    # Filter by category
    cat_filter = st.multiselect(
        "Filter by category",
        ["positive", "warning", "neutral"],
        default=["positive", "warning", "neutral"],
    )

    category_styles = {
        "positive": ("rgba(16,185,129,0.12)", "rgba(16,185,129,0.3)", "#6EE7B7"),
        "warning":  ("rgba(245,158,11,0.12)", "rgba(245,158,11,0.3)", "#FCD34D"),
        "neutral":  ("rgba(59,130,246,0.10)", "rgba(59,130,246,0.25)", "#93C5FD"),
    }

    filtered_insights = [i for i in insights if i["category"] in cat_filter]

    if not filtered_insights:
        st.info("No insights match the selected category filter.")
    else:
        # Display in 2-column grid
        for i in range(0, len(filtered_insights), 2):
            cols = st.columns(2)
            for j, col in enumerate(cols):
                idx = i + j
                if idx >= len(filtered_insights):
                    break
                ins = filtered_insights[idx]
                bg, border, title_color = category_styles.get(
                    ins["category"], category_styles["neutral"]
                )
                col.markdown(
                    f"<div class='insight-card' style='background:{bg};border-color:{border};height:100%;'>"
                    f"<div style='display:flex;align-items:center;gap:0.6rem;'>"
                    f"<span class='insight-icon'>{ins['icon']}</span>"
                    f"<span class='insight-title' style='color:{title_color}'>{ins['title']}</span>"
                    f"</div>"
                    f"<p class='insight-body' style='margin-top:0.5rem'>{ins['body']}</p>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

    # ── Supporting charts ──
    st.markdown("---")
    st.markdown("### 📈 Supporting Analysis")

    chart_tabs = st.tabs(["Revenue by Segment", "Satisfaction Distribution", "Income vs Revenue"])

    with chart_tabs[0]:
        if "Segment" in df.columns:
            seg_rev = df.groupby("Segment")["Previous_Purchase_Amount"].sum().reset_index()
            seg_rev.columns = ["Segment", "Revenue"]
            fig = px.bar(
                seg_rev, x="Segment", y="Revenue", color="Segment",
                color_discrete_map=SEGMENT_COLORS,
                title="Total Revenue by Customer Segment",
                text="Revenue",
            )
            fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"), showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    with chart_tabs[1]:
        fig_sat = px.histogram(
            df, x="Satisfaction_Score", nbins=20, color="Gender",
            title="Satisfaction Score Distribution",
            barmode="overlay", opacity=0.75,
            color_discrete_sequence=[PALETTE[0], PALETTE[3]],
        )
        fig_sat.add_vline(
            x=3.0, line_dash="dash", line_color="#EF4444",
            annotation_text="Churn Risk Threshold",
            annotation_font_color="#EF4444",
        )
        fig_sat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_sat, use_container_width=True)

    with chart_tabs[2]:
        fig_inc_rev = px.scatter(
            df, x="Annual_Income", y="Previous_Purchase_Amount",
            color="Membership_Type", size="Spending_Score",
            title="Annual Income vs Purchase Amount",
            color_discrete_sequence=PALETTE, opacity=0.75,
        )
        fig_inc_rev.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E2E8F0"),
        )
        st.plotly_chart(fig_inc_rev, use_container_width=True)
