"""
app.py
------
Entry point for the AI-Driven Customer Analytics Streamlit application.
Handles page routing, global CSS, and bootstrapping (data + models).
"""

import os
import sys

import streamlit as st

# Ensure project root is on the path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

# Bootstrap: generate data & models if they don't exist
from utils.helper import ensure_data_exists
from models.train_models import train_and_save, SEG_MODEL_PATH, PRED_MODEL_PATH

def _bootstrap():
    """Ensure dataset and trained models are present before first render."""
    ensure_data_exists()
    if not os.path.exists(SEG_MODEL_PATH) or not os.path.exists(PRED_MODEL_PATH):
        with st.spinner("Training ML models for the first time – please wait …"):
            train_and_save()

# ---------------------------------------------------------------------------
# Page configuration  (must be the first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI Customer Analytics",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS – glassmorphism + gradient theme
# ---------------------------------------------------------------------------

GLOBAL_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --primary:   #6C63FF;
    --secondary: #3B82F6;
    --accent:    #8B5CF6;
    --bg-start:  #0F0C29;
    --bg-mid:    #1a1150;
    --bg-end:    #24243e;
    --glass-bg:  rgba(255,255,255,0.06);
    --glass-border: rgba(255,255,255,0.12);
    --text-primary: #F1F5F9;
    --text-muted:   #94A3B8;
}

/* ── App background ── */
.stApp {
    background: linear-gradient(135deg, var(--bg-start) 0%, var(--bg-mid) 50%, var(--bg-end) 100%);
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #13104a 0%, #1e1b4b 100%) !important;
    border-right: 1px solid var(--glass-border);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3,
[data-testid="stSidebar"] label {
    color: #C4B5FD !important;
}

/* ── Glass card ── */
.glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    transition: transform 0.2s, box-shadow 0.2s;
}
.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(108,99,255,0.25);
}

/* ── KPI metric card ── */
.kpi-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.18), rgba(59,130,246,0.12));
    border: 1px solid rgba(108,99,255,0.35);
    border-radius: 16px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.kpi-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 48px rgba(108,99,255,0.3);
}
.kpi-label  { font-size: 0.78rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.07em; }
.kpi-value  { font-size: 2rem;   color: #E2E8F0; font-weight: 700; margin: 0.15rem 0; }
.kpi-delta  { font-size: 0.82rem; color: #10B981; }

/* ── Page title ── */
.page-title {
    font-size: 2rem; font-weight: 700;
    background: linear-gradient(90deg, #6C63FF, #3B82F6, #8B5CF6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.25rem;
}
.page-subtitle { color: var(--text-muted); font-size: 0.95rem; margin-bottom: 1.5rem; }

/* ── Streamlit widget overrides ── */
div[data-testid="stMetric"] {
    background: var(--glass-bg);
    border: 1px solid var(--glass-border);
    border-radius: 12px;
    padding: 1rem;
}
div[data-testid="stMetric"] label { color: var(--text-muted) !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #E2E8F0 !important; }

/* ── Dataframe ── */
.stDataFrame { border-radius: 12px; overflow: hidden; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, var(--primary), var(--secondary));
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.55rem 1.4rem;
    font-weight: 600;
    transition: opacity 0.2s, transform 0.15s;
}
.stButton > button:hover { opacity: 0.88; transform: translateY(-2px); }

/* ── Selectbox / slider labels ── */
[data-testid="stWidgetLabel"] { color: var(--text-muted) !important; }

/* ── Tab styling ── */
[data-testid="stTabs"] [role="tab"] {
    color: var(--text-muted);
    border-radius: 8px 8px 0 0;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--primary);
    border-bottom: 2px solid var(--primary);
}

/* ── Horizontal rule ── */
hr { border-color: var(--glass-border); }

/* ── Recommendation card ── */
.rec-card {
    background: linear-gradient(135deg, rgba(108,99,255,0.15), rgba(139,92,246,0.10));
    border: 1px solid rgba(139,92,246,0.3);
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.rec-title { font-weight: 600; color: #C4B5FD; font-size: 1rem; }
.rec-body  { color: var(--text-muted); font-size: 0.88rem; margin-top: 0.3rem; }

/* ── Insight card ── */
.insight-card {
    background: linear-gradient(135deg, rgba(16,185,129,0.12), rgba(6,182,212,0.08));
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 14px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
}
.insight-icon  { font-size: 1.6rem; }
.insight-title { font-weight: 600; color: #6EE7B7; font-size: 1rem; }
.insight-body  { color: var(--text-muted); font-size: 0.88rem; margin-top: 0.3rem; }
</style>
"""

# ---------------------------------------------------------------------------
# Page imports (after set_page_config)
# ---------------------------------------------------------------------------

from pages.dashboard      import show as show_dashboard
from pages.analytics      import show as show_analytics
from pages.segmentation   import show as show_segmentation
from pages.prediction     import show as show_prediction
from pages.insights       import show as show_insights
from pages.recommendations import show as show_recommendations


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    """Render the sidebar logo + nav and return the selected page name."""
    with st.sidebar:
        # Logo / branding
        logo_path = os.path.join(ROOT_DIR, "assets", "logo.png")
        if os.path.exists(logo_path):
            st.image(logo_path, use_container_width=True)
        else:
            st.markdown(
                "<h2 style='text-align:center;color:#6C63FF;'>🧠 AI Analytics</h2>",
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown(
            "<p style='color:#94A3B8;font-size:0.78rem;text-align:center;"
            "text-transform:uppercase;letter-spacing:0.1em;'>Navigation</p>",
            unsafe_allow_html=True,
        )

        pages = {
            "📊 Dashboard":        "Dashboard",
            "📈 Analytics":        "Analytics",
            "🎯 Segmentation":     "Segmentation",
            "🔮 Prediction":       "Prediction",
            "💡 AI Insights":      "Insights",
            "🎁 Recommendations":  "Recommendations",
        }

        # Use session_state to track current page
        if "page" not in st.session_state:
            st.session_state.page = "Dashboard"

        for label, name in pages.items():
            active = st.session_state.page == name
            btn_style = (
                "background:linear-gradient(90deg,rgba(108,99,255,0.3),rgba(59,130,246,0.2));"
                "border-left:3px solid #6C63FF;"
            ) if active else ""
            if st.sidebar.button(
                label,
                key=f"nav_{name}",
                use_container_width=True,
            ):
                st.session_state.page = name

        st.markdown("---")
        st.markdown(
            "<p style='color:#64748B;font-size:0.72rem;text-align:center;'>"
            "AI Customer Analytics v1.0<br/>© 2024 Analytics Platform</p>",
            unsafe_allow_html=True,
        )

    return st.session_state.page


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Inject global CSS
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    # Bootstrap data + models
    _bootstrap()

    # Sidebar navigation
    page = render_sidebar()

    # Route to selected page
    if page == "Dashboard":
        show_dashboard()
    elif page == "Analytics":
        show_analytics()
    elif page == "Segmentation":
        show_segmentation()
    elif page == "Prediction":
        show_prediction()
    elif page == "Insights":
        show_insights()
    elif page == "Recommendations":
        show_recommendations()


if __name__ == "__main__":
    main()
