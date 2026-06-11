"""
preprocessing.py
----------------
Handles missing values, encoding, scaling, and feature engineering
for the Customer Analytics platform.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_data(filepath: str) -> pd.DataFrame:
    """
    Load CSV data from the given filepath.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe.
    """
    try:
        df = pd.read_csv(filepath)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"Data file not found at: {filepath}")
    except Exception as exc:
        raise RuntimeError(f"Error loading data: {exc}") from exc


# ---------------------------------------------------------------------------
# Missing Value Handling
# ---------------------------------------------------------------------------

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values with appropriate defaults.
    Numeric columns -> median; Categorical columns -> mode.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with no missing values.
    """
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in [np.float64, np.int64, float, int]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
    return df


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode_categoricals(df: pd.DataFrame) -> tuple:
    """
    Label-encode all object/categorical columns.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    tuple[pd.DataFrame, dict]
        Encoded dataframe and a dict of {column: LabelEncoder}.
    """
    df = df.copy()
    encoders: dict = {}
    for col in df.select_dtypes(include=["object", "category"]).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
    return df, encoders


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def scale_features(
    df: pd.DataFrame, feature_cols: list
) -> tuple:
    """
    Apply StandardScaler to the specified feature columns.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list[str]
        Columns to scale.

    Returns
    -------
    tuple[pd.DataFrame, StandardScaler]
        DataFrame with scaled columns and the fitted scaler.
    """
    df = df.copy()
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])
    return df, scaler


# ---------------------------------------------------------------------------
# Feature Engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features that improve model performance.

    New columns:
    - Income_per_Age        : Annual Income / Age
    - Spend_to_Income_Ratio : Spending Score / Annual Income * 100
    - Engagement_Score      : mean of (Online_Visits, Purchase_Frequency, Satisfaction_Score normalised)
    - Customer_Value        : Previous_Purchase_Amount * Purchase_Frequency

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        DataFrame with additional engineered columns.
    """
    df = df.copy()

    # Guard against division by zero
    df["Income_per_Age"] = df["Annual_Income"] / df["Age"].replace(0, 1)

    df["Spend_to_Income_Ratio"] = (
        df["Spending_Score"] / df["Annual_Income"].replace(0, 1) * 100
    )

    df["Customer_Value"] = df["Previous_Purchase_Amount"] * df["Purchase_Frequency"]

    # Normalised engagement (0-1 scale from raw columns)
    max_visits = df["Online_Visits"].max() or 1
    max_freq = df["Purchase_Frequency"].max() or 1
    df["Engagement_Score"] = (
        df["Online_Visits"] / max_visits
        + df["Purchase_Frequency"] / max_freq
        + df["Satisfaction_Score"] / 5.0
    ) / 3.0

    return df


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------

def full_preprocessing_pipeline(
    df: pd.DataFrame, feature_cols=None
) -> tuple:
    """
    Run the complete preprocessing pipeline:
    handle missing -> engineer features -> encode -> scale.

    Parameters
    ----------
    df : pd.DataFrame
    feature_cols : list[str] | None
        Numeric columns to scale. If None, all numeric columns are used.

    Returns
    -------
    tuple[pd.DataFrame, dict, StandardScaler]
        Processed dataframe, encoders dict, fitted scaler.
    """
    df = handle_missing_values(df)
    df = engineer_features(df)
    df, encoders = encode_categoricals(df)

    if feature_cols is None:
        feature_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    df, scaler = scale_features(df, feature_cols)
    return df, encoders, scaler
