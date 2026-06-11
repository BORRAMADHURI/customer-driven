"""
pages/prediction.py
-------------------
Purchase Prediction page: user-input form -> Random Forest inference ->
probability display + marketing strategy suggestions.
"""

import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from utils.helper import load_model, PRED_MODEL_PATH
from utils.visualization import gauge_chart


# ---------------------------------------------------------------------------
# Marketing strategy map
# ---------------------------------------------------------------------------
MARKETING_STRATEGIES = {
    "likely": {
        "Gold": [
            "🎁 Offer an exclusive VIP bundle deal",
            "📧 Send personalised premium product recommendations",
            "🏆 Invite to loyalty programme with bonus points",
            "🚀 Provide early access to new product launches",
        ],
        "Platinum": [
            "💎 Upgrade to Platinum Concierge Service",
            "🎉 Host private sale events",
            "✈️  Offer travel or experience reward vouchers",
            "📞 Assign a dedicated account manager",
        ],
        "Silver": [
            "⭐ Upgrade reminder with benefit comparison",
            "🎟️  Flash sale invitation",
            "💰 Double-points weekend offer",
            "📱 Push notification for wishlist items",
        ],
        "Bronze": [
            "🎁 First-purchase bonus coupon",
            "📩 Welcome series with curated recommendations",
            "🤝 Referral reward programme",
            "🎯 Targeted category discount",
        ],
    },
    "unlikely": {
        "Gold": [
            "🔔 Re-engagement email with limited-time offer",
            "📊 Survey to understand drop-off reason",
            "🎁 Surprise freebie to reignite interest",
            "💬 Personal outreach from customer success team",
        ],
        "Platinum": [
            "📞 Personal call from account manager",
            "🎁 Exclusive win-back gift package",
            "🔑 Preview of upcoming premium features",
            "📊 Value recap: what they've gained so far",
        ],
        "Silver": [
            "💰 Significant discount coupon (20-30%)",
            "🔔 Abandoned cart reminder with incentive",
            "🆕 Highlight new arrivals in preferred category",
            "📢 Social proof: 'Others also bought'",
        ],
        "Bronze": [
            "🎯 Deep discount to trigger first purchase",
            "📧 Educational content about product benefits",
            "🤳 Social media retargeting campaign",
            "💬 Live chat pop-up with assistance offer",
        ],
    },
}


def _get_strategies(likely: bool, membership: str) -> list:
    """Return marketing strategy bullets for the given outcome + membership."""
    key = "likely" if likely else "unlikely"
    strategies = MARKETING_STRATEGIES.get(key, {})
    return strategies.get(membership, strategies.get("Bronze", []))


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

def show():
    """Render the Prediction page."""
    st.markdown("<div class='page-title'>🔮 Purchase Prediction</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='page-subtitle'>Enter customer attributes to predict purchase "
        "probability using a trained Random Forest classifier</div>",
        unsafe_allow_html=True,
    )

    pred_bundle = load_model(PRED_MODEL_PATH)
    if pred_bundle is None:
        st.error("Prediction model not found. Please restart the app to retrain.")
        return

    model = pred_bundle["model"]
    scaler = pred_bundle["scaler"]
    features = pred_bundle["features"]
    accuracy = pred_bundle.get("accuracy", 0)

    # Model accuracy banner
    st.markdown(
        f"<div class='glass-card' style='border-color:rgba(16,185,129,0.4);'>"
        f"<span style='color:#6EE7B7;font-weight:600;'>✅ Model Accuracy: "
        f"{accuracy*100:.2f}%</span>&nbsp;&nbsp;"
        f"<span style='color:#94A3B8;font-size:0.87rem;'>"
        f"Random Forest | 200 estimators | 80/20 train-test split</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Input form ──
    st.markdown("### 🧑 Customer Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.slider("Age", 18, 75, 35)
        annual_income = st.number_input(
            "Annual Income (₹)", min_value=10000, max_value=300000,
            value=60000, step=5000,
        )
        spending_score = st.slider("Spending Score", 1, 100, 50)

    with col2:
        gender = st.selectbox("Gender", ["Male", "Female"])
        purchase_frequency = st.slider("Purchase Frequency (per year)", 1, 30, 8)
        online_visits = st.slider("Online Visits (per month)", 1, 50, 12)

    with col3:
        membership = st.selectbox("Membership Type", ["Gold", "Silver", "Bronze", "Platinum"])
        satisfaction_score = st.slider("Satisfaction Score", 1.0, 5.0, 3.5, step=0.1)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict Purchase Likelihood", use_container_width=True)

    if predict_btn:
        # ── Encode inputs ──
        from sklearn.preprocessing import LabelEncoder
        genders = ["Female", "Male"]
        memberships = ["Bronze", "Gold", "Platinum", "Silver"]
        gender_enc = genders.index(gender) if gender in genders else 0
        membership_enc = memberships.index(membership) if membership in memberships else 0

        input_data = {
            "Age": age,
            "Annual_Income": annual_income,
            "Spending_Score": spending_score,
            "Purchase_Frequency": purchase_frequency,
            "Online_Visits": online_visits,
            "Satisfaction_Score": satisfaction_score,
            "Gender_enc": gender_enc,
            "Membership_enc": membership_enc,
        }

        # Ensure all model features are present
        input_row = [input_data.get(f, 0) for f in features]
        X = np.array(input_row).reshape(1, -1)
        X_scaled = scaler.transform(X)

        proba = model.predict_proba(X_scaled)[0]
        prob_purchase = proba[1]
        prob_no_purchase = proba[0]
        likely = prob_purchase >= 0.5
        confidence = max(prob_purchase, prob_no_purchase) * 100

        # ── Result display ──
        st.markdown("---")
        st.markdown("### 📊 Prediction Results")

        res_col1, res_col2, res_col3 = st.columns(3)

        with res_col1:
            st.plotly_chart(
                gauge_chart(prob_purchase * 100, "Purchase Probability", 100),
                use_container_width=True,
            )

        with res_col2:
            verdict_color = "#10B981" if likely else "#EF4444"
            verdict_text = "✅ Likely to Purchase" if likely else "❌ Not Likely to Purchase"
            st.markdown(
                f"<div class='glass-card' style='border-color:{verdict_color}55;text-align:center;padding:2rem'>"
                f"<div style='font-size:3rem'>{'🛒' if likely else '🚫'}</div>"
                f"<div style='font-size:1.25rem;font-weight:700;color:{verdict_color};margin-top:0.75rem'>"
                f"{verdict_text}</div>"
                f"<div style='color:#94A3B8;margin-top:0.5rem'>Confidence: "
                f"<strong style='color:#E2E8F0'>{confidence:.1f}%</strong></div>"
                f"</div>",
                unsafe_allow_html=True,
            )

        with res_col3:
            # Probability breakdown
            fig_prob = go.Figure(
                go.Bar(
                    x=["No Purchase", "Will Purchase"],
                    y=[prob_no_purchase * 100, prob_purchase * 100],
                    marker_color=["#EF4444", "#10B981"],
                    text=[f"{prob_no_purchase*100:.1f}%", f"{prob_purchase*100:.1f}%"],
                    textposition="outside",
                )
            )
            fig_prob.update_layout(
                title="Probability Breakdown",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#E2E8F0"),
                yaxis=dict(range=[0, 115], gridcolor="rgba(255,255,255,0.08)"),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        # ── Input summary ──
        st.markdown("#### 📋 Input Summary")
        summary_df = pd.DataFrame(
            {
                "Attribute": [
                    "Age", "Gender", "Annual Income", "Spending Score",
                    "Purchase Frequency", "Online Visits",
                    "Membership", "Satisfaction Score",
                ],
                "Value": [
                    age, gender, f"₹{annual_income:,}", spending_score,
                    purchase_frequency, online_visits,
                    membership, satisfaction_score,
                ],
            }
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        # ── Marketing strategies ──
        st.markdown("---")
        st.markdown("### 🎯 Suggested Marketing Strategy")
        strategies = _get_strategies(likely, membership)

        context_color = "#10B981" if likely else "#F59E0B"
        context_label = (
            "This customer shows strong purchase intent. "
            "Focus on conversion and upsell."
            if likely
            else "This customer needs re-engagement. "
            "Focus on incentives and personalised outreach."
        )
        st.markdown(
            f"<div class='glass-card' style='border-color:{context_color}40;'>"
            f"<span style='color:{context_color};font-weight:600;'>"
            f"{'🚀 High Intent Strategy' if likely else '🔄 Re-engagement Strategy'}</span>"
            f"<p style='color:#CBD5E1;margin:0.4rem 0 0'>{context_label}</p>"
            f"</div>",
            unsafe_allow_html=True,
        )

        for strat in strategies:
            st.markdown(
                f"<div class='rec-card'>"
                f"<div class='rec-title'>{strat}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    else:
        # Placeholder state
        st.markdown(
            "<div class='glass-card' style='text-align:center;padding:3rem;'>"
            "<div style='font-size:4rem'>🔮</div>"
            "<div style='color:#94A3B8;margin-top:1rem;font-size:1.05rem;'>"
            "Fill in the customer details above and click "
            "<strong style='color:#6C63FF'>Predict Purchase Likelihood</strong> "
            "to see results.</div>"
            "</div>",
            unsafe_allow_html=True,
        )
