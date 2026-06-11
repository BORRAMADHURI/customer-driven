"""
train_models.py
---------------
Trains and saves both ML models:
  1. KMeans customer segmentation  -> customer_segmentation.pkl
  2. Random Forest purchase prediction -> purchase_prediction.pkl

Can be run standalone:
    python models/train_models.py
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# Ensure project root is importable
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

DATA_PATH = os.path.join(ROOT_DIR, "data", "customer_data.csv")
SEG_MODEL_PATH = os.path.join(ROOT_DIR, "models", "customer_segmentation.pkl")
PRED_MODEL_PATH = os.path.join(ROOT_DIR, "models", "purchase_prediction.pkl")

# Segment label mapping (cluster id -> name)
SEGMENT_LABELS = {
    0: "Premium Customers",
    1: "High Value Customers",
    2: "Regular Customers",
    3: "Budget Customers",
    4: "Potential Customers",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_or_generate_data() -> pd.DataFrame:
    """Load CSV or generate it if missing."""
    if not os.path.exists(DATA_PATH):
        from data.generate_data import generate_customer_data
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df = generate_customer_data(500)
        df.to_csv(DATA_PATH, index=False)
        print(f"  Generated dataset -> {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def _encode_column(series: pd.Series) -> np.ndarray:
    """Label-encode a categorical series."""
    le = LabelEncoder()
    return le.fit_transform(series.astype(str))


# ---------------------------------------------------------------------------
# Segmentation model
# ---------------------------------------------------------------------------

def train_segmentation(df: pd.DataFrame) -> tuple:
    """
    Train KMeans with 5 clusters on income, spending, age, frequency,
    online visits, and satisfaction.

    Returns
    -------
    tuple
        (fitted KMeans, fitted StandardScaler, feature column names)
    """
    features = [
        "Annual_Income", "Spending_Score", "Age",
        "Purchase_Frequency", "Online_Visits", "Satisfaction_Score",
    ]
    X = df[features].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans.fit(X_scaled)

    return kmeans, scaler, features


# ---------------------------------------------------------------------------
# Prediction model
# ---------------------------------------------------------------------------

def _create_purchase_target(df: pd.DataFrame) -> pd.Series:
    """
    Derive a binary 'will purchase' target from existing features.
    A customer is labelled 1 (likely to purchase) if their combined
    engagement score is above median.
    """
    score = (
        df["Spending_Score"] / 100
        + df["Purchase_Frequency"] / df["Purchase_Frequency"].max()
        + df["Online_Visits"] / df["Online_Visits"].max()
        + df["Satisfaction_Score"] / 5
    ) / 4
    return (score >= score.median()).astype(int)


def train_prediction(df: pd.DataFrame) -> tuple:
    """
    Train a Random Forest classifier to predict purchase likelihood.

    Returns
    -------
    tuple
        (fitted RandomForestClassifier, fitted StandardScaler, feature names, accuracy)
    """
    features = [
        "Age", "Annual_Income", "Spending_Score",
        "Purchase_Frequency", "Online_Visits",
        "Satisfaction_Score",
        "Gender_enc", "Membership_enc",
    ]

    df = df.copy()
    df["Gender_enc"] = _encode_column(df["Gender"])
    df["Membership_enc"] = _encode_column(df["Membership_Type"])

    y = _create_purchase_target(df)
    X = df[features]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    clf = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42, n_jobs=-1
    )
    clf.fit(X_train_sc, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test_sc))
    print(f"  Prediction model accuracy: {acc:.4f}")

    return clf, scaler, features, acc


# ---------------------------------------------------------------------------
# Save / load utilities
# ---------------------------------------------------------------------------

def train_and_save():
    """Full training pipeline – called automatically when models are missing."""
    print("Training ML models …")
    os.makedirs(os.path.dirname(SEG_MODEL_PATH), exist_ok=True)

    df = _load_or_generate_data()

    # --- Segmentation ---
    print("  Training KMeans segmentation …")
    kmeans, seg_scaler, seg_features = train_segmentation(df)
    joblib.dump(
        {"model": kmeans, "scaler": seg_scaler, "features": seg_features},
        SEG_MODEL_PATH,
    )
    print(f"  Saved segmentation model -> {SEG_MODEL_PATH}")

    # --- Prediction ---
    print("  Training Random Forest predictor …")
    clf, pred_scaler, pred_features, acc = train_prediction(df)
    joblib.dump(
        {
            "model": clf,
            "scaler": pred_scaler,
            "features": pred_features,
            "accuracy": acc,
        },
        PRED_MODEL_PATH,
    )
    print(f"  Saved prediction model   -> {PRED_MODEL_PATH}")
    print("Done.")


if __name__ == "__main__":
    train_and_save()
