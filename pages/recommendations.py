"""
pages/recommendations.py
------------------------
Recommendation Engine page: personalised offer cards per customer segment,
with product and campaign suggestions.
"""

import os
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import (
    get_data, sidebar_filters, load_model, SEG_MODEL_PATH,
    assign_segment_labels, SEGMENT_COLORS, SEGMENT_ICONS, format_currency,
)
from utils.visualization import PALETTE


# ---------------------------------------------------------------------------
# Recommendation catalogue
# ---------------------------------------------------------------------------

RECOMMENDATIONS = {
    "Premium Customers": {
        "tagline": "Exclusive experiences for our most valued members",
        "color": "#6C63FF",
        "offers": [
            {
                "icon": "👑",
                "title": "VIP Membership Upgrade",
                "desc": "Complimentary upgrade to our top-tier VIP programme with dedicated concierge service, priority shipping, and exclusive member events.",
                "cta": "Activate VIP",
            },
            {
                "icon": "🛍️",
                "title": "Luxury Product Early Access",
                "desc": "Be the first to shop new luxury collections 48 hours before the general public — curated picks based on past purchases.",
                "cta": "Shop Early Access",
            },
            {
                "icon": "🎁",
                "title": "Personalised Gift Box",
                "desc": "A handpicked selection of premium products delivered to their door — no purchase required.",
                "cta": "Send Gift",
            },
            {
                "icon": "✈️",
                "title": "Travel Reward Voucher",
                "desc": "Earn travel credits redeemable with partner airlines and hotels for every ₹10,000 spent.",
                "cta": "Earn Credits",
            },
            {
                "icon": "🏆",
                "title": "Exclusive Loyalty Points Boost",
                "desc": "Triple loyalty points for the next 30 days — accelerated path to Platinum rewards.",
                "cta": "Activate Boost",
            },
        ],
    },
    "High Value Customers": {
        "tagline": "Premium offers to elevate your shopping experience",
        "color": "#3B82F6",
        "offers": [
            {
                "icon": "⭐",
                "title": "Gold Member Upgrade Offer",
                "desc": "Upgrade to Gold membership for just ₹999/year and unlock free express shipping, priority support, and member-only sales.",
                "cta": "Upgrade Now",
            },
            {
                "icon": "💰",
                "title": "Double Points Weekend",
                "desc": "Every purchase this weekend earns 2× loyalty points — valid on all categories.",
                "cta": "Shop Now",
            },
            {
                "icon": "🎟️",
                "title": "Exclusive Flash Sale Invite",
                "desc": "Access a 24-hour flash sale with up to 40% off premium brands — invite-only event.",
                "cta": "View Sale",
            },
            {
                "icon": "📦",
                "title": "Curated Product Bundles",
                "desc": "Save up to 25% on expertly curated product bundles matched to your purchase history.",
                "cta": "Explore Bundles",
            },
        ],
    },
    "Regular Customers": {
        "tagline": "Great deals to keep you coming back",
        "color": "#10B981",
        "offers": [
            {
                "icon": "🔖",
                "title": "Loyalty Cashback Offer",
                "desc": "Get 10% cashback on your next three orders — credited automatically to your wallet.",
                "cta": "Activate Cashback",
            },
            {
                "icon": "📧",
                "title": "Weekly Deal Newsletter",
                "desc": "Personalised weekly digest of top deals in your favourite categories, delivered every Monday.",
                "cta": "Subscribe",
            },
            {
                "icon": "🤝",
                "title": "Referral Reward",
                "desc": "Refer a friend and earn ₹500 credits for each successful referral — no limit.",
                "cta": "Refer Friends",
            },
            {
                "icon": "🆙",
                "title": "Tier Progress Challenge",
                "desc": "You're only a few purchases away from Silver status. Here's a personalised challenge to get there faster.",
                "cta": "See Challenge",
            },
        ],
    },
    "Budget Customers": {
        "tagline": "Maximum value for every rupee spent",
        "color": "#F59E0B",
        "offers": [
            {
                "icon": "🎫",
                "title": "25% Off Coupon",
                "desc": "Use code SAVE25 at checkout for 25% off any order above ₹499 — valid for 7 days.",
                "cta": "Use Coupon",
            },
            {
                "icon": "💳",
                "title": "EMI Zero-Cost Option",
                "desc": "Split your purchase into 3 or 6 easy instalments at zero extra cost — making premium affordable.",
                "cta": "Shop on EMI",
            },
            {
                "icon": "🌟",
                "title": "Seasonal Mega Sale",
                "desc": "Upcoming seasonal sale with up to 70% off across 10,000+ products — set a reminder now.",
                "cta": "Set Reminder",
            },
            {
                "icon": "📱",
                "title": "App-Exclusive Discount",
                "desc": "Download our app and get an additional 5% off every order placed through the mobile app.",
                "cta": "Download App",
            },
            {
                "icon": "🔄",
                "title": "Cashback on Next Purchase",
                "desc": "Shop today and receive 15% cashback on your next purchase — stacks with existing promotions.",
                "cta": "Shop & Earn",
            },
        ],
    },
    "Potential Customers": {
        "tagline": "Welcome! Here's everything to get you started",
        "color": "#EC4899",
        "offers": [
            {
                "icon": "🎉",
                "title": "Welcome Bonus — ₹300 Credits",
                "desc": "Claim ₹300 shopping credits as a welcome gift — valid on your first two orders.",
                "cta": "Claim Credits",
            },
            {
                "icon": "📚",
                "title": "Onboarding Guide",
                "desc": "A step-by-step personalised guide to discover the best features, deals, and categories for your interests.",
                "cta": "Start Guide",
            },
            {
                "icon": "🏅",
                "title": "First Purchase Badge",
                "desc": "Complete your first purchase to unlock the Explorer badge and gain access to member-only deals.",
                "cta": "Make First Purchase",
            },
            {
                "icon": "👥",
                "title": "Community & Reviews",
                "desc": "Join our community, write product reviews, and earn bonus points redeemable on future orders.",
                "cta": "Join Community",
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _render_offer_card(offer: dict, color: str):
    """Render a single offer as an HTML card."""
    return (
        f"<div class='rec-card' style='border-color:{color}55;'>"
        f"<div style='display:flex;align-items:center;gap:0.6rem;margin-bottom:0.4rem;'>"
        f"<span style='font-size:1.6rem'>{offer['icon']}</span>"
        f"<span class='rec-title' style='color:{color}'>{offer['title']}</span>"
        f"</div>"
        f"<p class='rec-body'>{offer['desc']}</p>"
        f"<span style='display:inline-block;margin-top:0.5rem;padding:0.25rem 0.8rem;"
        f"border-radius:20px;border:1px solid {color}80;color:{color};"
        f"font-size:0.78rem;font-weight:600;'>{offer['cta']} →</span>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def show():
    """Render the Recommendations page."""
    st.markdown("<div class='page-title'>🎁 Recommendation Engine</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Personalised offer cards tailored to each customer "
        "segment — powered by behavioural analytics</div>",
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
    else:
        df = df.copy()
        df["Segment"] = "Regular Customers"

    # ── Segment selector ──
    all_segments = list(RECOMMENDATIONS.keys())
    st.markdown("### 🎯 Select Segment to View Recommendations")

    seg_cols = st.columns(len(all_segments))
    if "rec_segment" not in st.session_state:
        st.session_state.rec_segment = all_segments[0]

    for col, seg in zip(seg_cols, all_segments):
        icon = SEGMENT_ICONS.get(seg, "👤")
        color = SEGMENT_COLORS.get(seg, "#6C63FF")
        cnt = (df["Segment"] == seg).sum()
        active = st.session_state.rec_segment == seg
        border = f"border:2px solid {color};" if active else f"border:1px solid {color}40;"
        col.markdown(
            f"<div style='text-align:center;{border}border-radius:12px;padding:0.7rem 0.3rem;"
            f"cursor:pointer;background:{'rgba(108,99,255,0.15)' if active else 'rgba(255,255,255,0.04)'};'>"
            f"<div style='font-size:1.6rem'>{icon}</div>"
            f"<div style='color:{color};font-size:0.8rem;font-weight:600'>{seg}</div>"
            f"<div style='color:#64748B;font-size:0.72rem'>{cnt} customers</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        if col.button(f"Select", key=f"rec_btn_{seg}", use_container_width=True):
            st.session_state.rec_segment = seg

    selected = st.session_state.rec_segment
    rec_data = RECOMMENDATIONS.get(selected, RECOMMENDATIONS["Regular Customers"])
    color = rec_data["color"]
    icon = SEGMENT_ICONS.get(selected, "👤")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Header ──
    st.markdown(
        f"<div class='glass-card' style='border-color:{color}55;'>"
        f"<div style='display:flex;align-items:center;gap:1rem;'>"
        f"<span style='font-size:2.5rem'>{icon}</span>"
        f"<div>"
        f"<div style='font-size:1.3rem;font-weight:700;color:{color};'>{selected}</div>"
        f"<div style='color:#94A3B8;font-size:0.9rem'>{rec_data['tagline']}</div>"
        f"</div>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # ── Offer cards in grid ──
    st.markdown("#### 🎁 Personalised Offers")
    offers = rec_data["offers"]

    # Render in 2-column grid
    for i in range(0, len(offers), 2):
        c1, c2 = st.columns(2)
        c1.markdown(_render_offer_card(offers[i], color), unsafe_allow_html=True)
        if i + 1 < len(offers):
            c2.markdown(_render_offer_card(offers[i + 1], color), unsafe_allow_html=True)

    # ── Segment customers sample ──
    st.markdown("---")
    st.markdown(f"#### 👥 {selected} — Customer Sample")

    seg_customers = df[df["Segment"] == selected].head(15)
    if not seg_customers.empty:
        display_cols = [
            "CustomerID", "Gender", "Age", "City",
            "Annual_Income", "Spending_Score", "Membership_Type",
            "Satisfaction_Score", "Purchase_Frequency",
        ]
        available_cols = [c for c in display_cols if c in seg_customers.columns]
        st.dataframe(seg_customers[available_cols], use_container_width=True, hide_index=True)
    else:
        st.info(f"No customers in {selected} with the current filters.")

    # ── Segment comparison chart ──
    st.markdown("---")
    st.markdown("#### 📊 Segment Revenue Comparison")

    seg_rev = df.groupby("Segment").agg(
        Customers=("CustomerID", "count"),
        Avg_Income=("Annual_Income", "mean"),
        Avg_Spending=("Spending_Score", "mean"),
        Total_Revenue=("Previous_Purchase_Amount", "sum"),
    ).reset_index()

    fig = px.bar(
        seg_rev, x="Segment", y="Total_Revenue", color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        title="Total Revenue by Customer Segment",
        text="Total_Revenue",
    )
    fig.update_traces(texttemplate="₹%{text:,.0f}", textposition="outside")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E2E8F0"), showlegend=False,
        yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary table
    seg_rev_display = seg_rev.copy()
    seg_rev_display["Avg_Income"] = seg_rev_display["Avg_Income"].apply(
        lambda x: format_currency(x)
    )
    seg_rev_display["Total_Revenue"] = seg_rev_display["Total_Revenue"].apply(
        lambda x: format_currency(x)
    )
    seg_rev_display.columns = [
        "Segment", "# Customers", "Avg Income", "Avg Spending Score", "Total Revenue"
    ]
    st.dataframe(seg_rev_display, use_container_width=True, hide_index=True)
