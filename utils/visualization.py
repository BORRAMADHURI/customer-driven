"""
visualization.py
----------------
Reusable Plotly chart functions used across all dashboard pages.
Every function returns a plotly Figure object that can be rendered
with st.plotly_chart().
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Colour palette & theme defaults
# ---------------------------------------------------------------------------

PALETTE = [
    "#6C63FF", "#3B82F6", "#8B5CF6", "#06B6D4",
    "#10B981", "#F59E0B", "#EF4444", "#EC4899",
    "#14B8A6", "#F97316",
]

SEGMENT_COLORS = {
    "Premium Customers":   "#6C63FF",
    "High Value Customers": "#3B82F6",
    "Regular Customers":   "#10B981",
    "Budget Customers":    "#F59E0B",
    "Potential Customers": "#EC4899",
}

_LAYOUT_DEFAULTS = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#E2E8F0", family="Inter, sans-serif"),
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(
        bgcolor="rgba(255,255,255,0.05)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
    ),
)


def _apply_theme(fig: go.Figure) -> go.Figure:
    """Apply the dark glassmorphism theme to any figure."""
    fig.update_layout(**_LAYOUT_DEFAULTS)
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.08)",
        zerolinecolor="rgba(255,255,255,0.15)",
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.08)",
        zerolinecolor="rgba(255,255,255,0.15)",
    )
    return fig


# ---------------------------------------------------------------------------
# Distribution charts
# ---------------------------------------------------------------------------

def age_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of customer age distribution."""
    fig = px.histogram(
        df, x="Age", nbins=20, title="Age Distribution",
        color_discrete_sequence=[PALETTE[0]],
        labels={"Age": "Age (years)", "count": "Customers"},
    )
    fig.update_traces(marker_line_color="rgba(255,255,255,0.3)", marker_line_width=1)
    return _apply_theme(fig)


def gender_distribution(df: pd.DataFrame) -> go.Figure:
    """Donut chart for gender distribution."""
    counts = df["Gender"].value_counts()
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.55,
            marker=dict(colors=[PALETTE[0], PALETTE[3]], line=dict(color="#1E1B4B", width=2)),
            textinfo="label+percent",
        )
    )
    fig.update_layout(title="Gender Distribution", **_LAYOUT_DEFAULTS)
    return fig


def income_distribution(df: pd.DataFrame) -> go.Figure:
    """Box plot of annual income."""
    fig = px.box(
        df, y="Annual_Income", color="Gender",
        title="Income Distribution by Gender",
        color_discrete_sequence=[PALETTE[0], PALETTE[3]],
    )
    return _apply_theme(fig)


def spending_distribution(df: pd.DataFrame) -> go.Figure:
    """Histogram of spending score."""
    fig = px.histogram(
        df, x="Spending_Score", nbins=20,
        title="Spending Score Distribution",
        color_discrete_sequence=[PALETTE[1]],
    )
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Categorical analysis
# ---------------------------------------------------------------------------

def occupation_analysis(df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart – average spending by occupation."""
    occ = (
        df.groupby("Occupation")["Spending_Score"]
        .mean()
        .sort_values()
        .reset_index()
    )
    fig = px.bar(
        occ, x="Spending_Score", y="Occupation", orientation="h",
        title="Average Spending Score by Occupation",
        color="Spending_Score",
        color_continuous_scale=["#3B82F6", "#6C63FF", "#8B5CF6"],
    )
    return _apply_theme(fig)


def city_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart of customer count per city."""
    city = df["City"].value_counts().reset_index()
    city.columns = ["City", "Count"]
    fig = px.bar(
        city, x="City", y="Count", title="Customer Distribution by City",
        color="Count", color_continuous_scale=["#3B82F6", "#6C63FF"],
    )
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------

def correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of numeric feature correlations."""
    numeric_cols = [
        "Age", "Annual_Income", "Spending_Score",
        "Purchase_Frequency", "Previous_Purchase_Amount",
        "Online_Visits", "Satisfaction_Score",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    corr = df[available].corr()

    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="Viridis",
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=10),
            hoverongaps=False,
        )
    )
    fig.update_layout(title="Feature Correlation Heatmap", **_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Scatter / relational
# ---------------------------------------------------------------------------

def income_vs_spending_scatter(df: pd.DataFrame, color_col: str = "Gender") -> go.Figure:
    """Scatter plot of Income vs Spending Score."""
    fig = px.scatter(
        df, x="Annual_Income", y="Spending_Score", color=color_col,
        hover_data=["CustomerID", "Age", "Occupation"],
        title="Annual Income vs Spending Score",
        color_discrete_sequence=PALETTE,
        opacity=0.75,
    )
    return _apply_theme(fig)


def scatter_3d(df: pd.DataFrame, segment_col: str = "Segment") -> go.Figure:
    """3-D scatter for cluster visualisation."""
    fig = px.scatter_3d(
        df, x="Annual_Income", y="Spending_Score", z="Age",
        color=segment_col,
        title="3D Customer Segmentation",
        color_discrete_sequence=PALETTE,
        opacity=0.8,
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(**_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Box plots
# ---------------------------------------------------------------------------

def spending_by_membership(df: pd.DataFrame) -> go.Figure:
    """Box plot of spending score by membership type."""
    fig = px.box(
        df, x="Membership_Type", y="Spending_Score",
        color="Membership_Type",
        title="Spending Score by Membership Type",
        color_discrete_sequence=PALETTE,
    )
    return _apply_theme(fig)


def income_by_occupation_box(df: pd.DataFrame) -> go.Figure:
    """Box plot of annual income by occupation."""
    fig = px.box(
        df, x="Occupation", y="Annual_Income",
        color="Occupation",
        title="Annual Income by Occupation",
        color_discrete_sequence=PALETTE,
    )
    fig.update_xaxes(tickangle=30)
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Treemap / Sunburst
# ---------------------------------------------------------------------------

def treemap_segments(df: pd.DataFrame) -> go.Figure:
    """Treemap showing customer count per segment and city."""
    if "Segment" not in df.columns:
        return go.Figure()
    fig = px.treemap(
        df, path=["Segment", "City"],
        title="Customer Segments by City",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(**_LAYOUT_DEFAULTS)
    return fig


def sunburst_chart(df: pd.DataFrame) -> go.Figure:
    """Sunburst chart: Gender -> Membership -> Segment."""
    if "Segment" not in df.columns:
        path = ["Gender", "Membership_Type", "Occupation"]
    else:
        path = ["Gender", "Membership_Type", "Segment"]
    fig = px.sunburst(
        df, path=path, title="Customer Hierarchy",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(**_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# Cluster plots
# ---------------------------------------------------------------------------

def cluster_2d(df: pd.DataFrame) -> go.Figure:
    """2-D PCA cluster plot coloured by segment."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    numeric_cols = [
        "Age", "Annual_Income", "Spending_Score",
        "Purchase_Frequency", "Online_Visits",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    scaled = StandardScaler().fit_transform(df[available].fillna(0))
    pcs = PCA(n_components=2).fit_transform(scaled)

    plot_df = pd.DataFrame(
        {"PC1": pcs[:, 0], "PC2": pcs[:, 1], "Segment": df["Segment"]}
    )
    fig = px.scatter(
        plot_df, x="PC1", y="PC2", color="Segment",
        title="2D Customer Segmentation (PCA)",
        color_discrete_map=SEGMENT_COLORS,
        opacity=0.8,
    )
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Line charts
# ---------------------------------------------------------------------------

def monthly_spending_line(df: pd.DataFrame) -> go.Figure:
    """
    Simulated monthly spending trend (uses age-binned proxy since
    the raw data has no timestamp).
    """
    bins = [18, 25, 35, 45, 55, 65, 75]
    labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    df = df.copy()
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels)
    trend = (
        df.groupby("Age_Group", observed=True)["Spending_Score"].mean().reset_index()
    )
    fig = px.line(
        trend, x="Age_Group", y="Spending_Score",
        title="Average Spending Score by Age Group",
        markers=True,
        color_discrete_sequence=[PALETTE[0]],
    )
    return _apply_theme(fig)


# ---------------------------------------------------------------------------
# Pie charts
# ---------------------------------------------------------------------------

def membership_pie(df: pd.DataFrame) -> go.Figure:
    """Pie chart of membership type distribution."""
    counts = df["Membership_Type"].value_counts()
    fig = go.Figure(
        go.Pie(
            labels=counts.index,
            values=counts.values,
            marker=dict(colors=PALETTE, line=dict(color="#1E1B4B", width=2)),
            textinfo="label+percent",
        )
    )
    fig.update_layout(title="Membership Distribution", **_LAYOUT_DEFAULTS)
    return fig


# ---------------------------------------------------------------------------
# KPI helpers
# ---------------------------------------------------------------------------

def gauge_chart(value: float, title: str, max_val: float = 100) -> go.Figure:
    """Gauge / indicator chart for a single KPI."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title, "font": {"color": "#E2E8F0"}},
            gauge={
                "axis": {"range": [0, max_val], "tickcolor": "#E2E8F0"},
                "bar": {"color": "#6C63FF"},
                "bgcolor": "rgba(255,255,255,0.05)",
                "steps": [
                    {"range": [0, max_val * 0.4], "color": "rgba(239,68,68,0.3)"},
                    {"range": [max_val * 0.4, max_val * 0.7], "color": "rgba(245,158,11,0.3)"},
                    {"range": [max_val * 0.7, max_val], "color": "rgba(16,185,129,0.3)"},
                ],
            },
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#E2E8F0"), margin=dict(l=20, r=20, t=60, b=20))
    return fig
