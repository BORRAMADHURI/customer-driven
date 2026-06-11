"""
helper.py
---------
Model loading, CSV/PDF export, sidebar utilities, and formatting helpers.
"""

import io
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "customer_data.csv")
SEG_MODEL_PATH = os.path.join(ROOT_DIR, "models", "customer_segmentation.pkl")
PRED_MODEL_PATH = os.path.join(ROOT_DIR, "models", "purchase_prediction.pkl")


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def load_model(path: str):
    """
    Load a joblib-serialised model from disk.

    Parameters
    ----------
    path : str
        Absolute path to the .pkl file.

    Returns
    -------
    Loaded model object or None on failure.
    """
    try:
        return joblib.load(path)
    except FileNotFoundError:
        st.warning(f"Model file not found: {path}")
        return None
    except Exception as exc:
        st.error(f"Error loading model from {path}: {exc}")
        return None


def ensure_models_exist():
    """
    Check whether model files exist; if not, train and save them
    so the app can always start without manual pre-training.
    """
    seg_exists = os.path.exists(SEG_MODEL_PATH)
    pred_exists = os.path.exists(PRED_MODEL_PATH)

    if not seg_exists or not pred_exists:
        from models.train_models import train_and_save  # local import to avoid circular deps
        train_and_save()


def ensure_data_exists():
    """
    Check whether the CSV data file exists; if not, generate it.
    """
    if not os.path.exists(DATA_PATH):
        from data.generate_data import generate_customer_data
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df = generate_customer_data(500)
        df.to_csv(DATA_PATH, index=False)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def get_data() -> pd.DataFrame:
    """Return the customer DataFrame (cached for 5 minutes)."""
    ensure_data_exists()
    return pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to UTF-8 CSV bytes for st.download_button."""
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Convert a DataFrame to Excel bytes for download."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="CustomerData")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PDF report generation
# ---------------------------------------------------------------------------

def generate_pdf_report(df: pd.DataFrame, report_title: str = "Customer Analytics Report") -> bytes:
    """
    Generate a simple PDF summary report using fpdf2.

    Parameters
    ----------
    df : pd.DataFrame
        The customer dataframe.
    report_title : str

    Returns
    -------
    bytes
        PDF file as bytes.
    """
    try:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)

        # Title
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_text_color(108, 99, 255)
        pdf.cell(0, 12, report_title, ln=True, align="C")
        pdf.ln(4)

        # Sub-heading
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 8, "AI-Driven Customer Analytics Platform", ln=True, align="C")
        pdf.ln(6)

        # Summary stats
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 10, "Executive Summary", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(60, 60, 60)

        stats = {
            "Total Customers": len(df),
            "Average Age": f"{df['Age'].mean():.1f} years",
            "Average Annual Income": f"₹{df['Annual_Income'].mean():,.0f}",
            "Average Spending Score": f"{df['Spending_Score'].mean():.1f}",
            "Average Satisfaction Score": f"{df['Satisfaction_Score'].mean():.2f} / 5.0",
        }
        for key, val in stats.items():
            pdf.cell(0, 8, f"  {key}: {val}", ln=True)

        pdf.ln(4)

        # Segment distribution (if available)
        if "Segment" in df.columns:
            pdf.set_font("Helvetica", "B", 13)
            pdf.set_text_color(30, 30, 30)
            pdf.cell(0, 10, "Customer Segments", ln=True)
            pdf.set_font("Helvetica", "", 11)
            pdf.set_text_color(60, 60, 60)
            seg_counts = df["Segment"].value_counts()
            for seg, cnt in seg_counts.items():
                pdf.cell(0, 8, f"  {seg}: {cnt} customers ({cnt/len(df)*100:.1f}%)", ln=True)
            pdf.ln(4)

        # Top cities
        pdf.set_font("Helvetica", "B", 13)
        pdf.set_text_color(30, 30, 30)
        pdf.cell(0, 10, "Top Cities by Customer Count", ln=True)
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(60, 60, 60)
        for city, cnt in df["City"].value_counts().head(5).items():
            pdf.cell(0, 8, f"  {city}: {cnt} customers", ln=True)

        pdf.ln(6)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 8, "Generated by AI-Driven Customer Analytics Platform", ln=True, align="C")

        return bytes(pdf.output())
    except Exception as exc:
        # Fallback: return a plain-text "PDF"
        return f"PDF generation failed: {exc}\n\nRaw summary:\n{df.describe().to_string()}".encode()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def format_currency(value: float, symbol: str = "₹") -> str:
    """Format a number as a currency string."""
    if value >= 1_000_000:
        return f"{symbol}{value/1_000_000:.2f}M"
    if value >= 1_000:
        return f"{symbol}{value/1_000:.1f}K"
    return f"{symbol}{value:.0f}"


def format_number(value: float) -> str:
    """Format a large number with K/M suffix."""
    if value >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value/1_000:.1f}K"
    return str(int(value))


# ---------------------------------------------------------------------------
# Sidebar helpers
# ---------------------------------------------------------------------------

def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """
    Render sidebar filter widgets and return filtered dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe based on sidebar selections.
    """
    st.sidebar.markdown("## 🔍 Filters")

    # Gender
    genders = ["All"] + sorted(df["Gender"].unique().tolist())
    selected_gender = st.sidebar.selectbox("Gender", genders)

    # Age range
    min_age, max_age = int(df["Age"].min()), int(df["Age"].max())
    age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

    # Income range
    min_inc = int(df["Annual_Income"].min())
    max_inc = int(df["Annual_Income"].max())
    income_range = st.sidebar.slider(
        "Annual Income (₹)", min_inc, max_inc, (min_inc, max_inc), step=5000
    )

    # City
    cities = ["All"] + sorted(df["City"].unique().tolist())
    selected_city = st.sidebar.selectbox("City", cities)

    # Membership
    memberships = ["All"] + sorted(df["Membership_Type"].unique().tolist())
    selected_membership = st.sidebar.selectbox("Membership Type", memberships)

    # Apply filters
    filtered = df.copy()

    if selected_gender != "All":
        filtered = filtered[filtered["Gender"] == selected_gender]

    filtered = filtered[
        (filtered["Age"] >= age_range[0]) & (filtered["Age"] <= age_range[1])
    ]
    filtered = filtered[
        (filtered["Annual_Income"] >= income_range[0])
        & (filtered["Annual_Income"] <= income_range[1])
    ]

    if selected_city != "All":
        filtered = filtered[filtered["City"] == selected_city]

    if selected_membership != "All":
        filtered = filtered[filtered["Membership_Type"] == selected_membership]

    return filtered


# ---------------------------------------------------------------------------
# Segment labelling
# ---------------------------------------------------------------------------

SEGMENT_LABELS = {
    0: "Premium Customers",
    1: "High Value Customers",
    2: "Regular Customers",
    3: "Budget Customers",
    4: "Potential Customers",
}

SEGMENT_COLORS = {
    "Premium Customers":    "#6C63FF",
    "High Value Customers": "#3B82F6",
    "Regular Customers":    "#10B981",
    "Budget Customers":     "#F59E0B",
    "Potential Customers":  "#EC4899",
}

SEGMENT_ICONS = {
    "Premium Customers":    "💎",
    "High Value Customers": "⭐",
    "Regular Customers":    "👤",
    "Budget Customers":     "💰",
    "Potential Customers":  "🚀",
}


def assign_segment_labels(cluster_series: pd.Series) -> pd.Series:
    """Map numeric cluster IDs to human-readable segment names."""
    return cluster_series.map(SEGMENT_LABELS).fillna("Unknown")
