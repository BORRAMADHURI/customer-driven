"""
Script to generate synthetic customer data for the analytics platform.
Run this standalone if customer_data.csv is missing.
"""

import numpy as np
import pandas as pd
import os

def generate_customer_data(n=500, seed=42):
    """Generate realistic synthetic customer dataset."""
    np.random.seed(seed)

    customer_ids = [f"CUST{str(i).zfill(4)}" for i in range(1, n + 1)]

    genders = np.random.choice(["Male", "Female"], size=n, p=[0.48, 0.52])

    ages = np.clip(np.random.normal(38, 12, n).astype(int), 18, 75)

    annual_income = np.clip(
        np.random.normal(65000, 28000, n).astype(int), 15000, 200000
    )

    # Spending score correlated with income
    spending_score = np.clip(
        (annual_income / 200000) * 60 + np.random.normal(20, 15, n), 1, 100
    ).astype(int)

    purchase_frequency = np.clip(
        np.random.poisson(8, n), 1, 30
    )

    cities = np.random.choice(
        ["Mumbai", "Delhi", "Bangalore", "Chennai", "Hyderabad",
         "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Surat"],
        size=n,
        p=[0.18, 0.16, 0.14, 0.10, 0.10, 0.09, 0.08, 0.07, 0.05, 0.03],
    )

    occupations = np.random.choice(
        ["Engineer", "Doctor", "Teacher", "Business Owner",
         "Student", "Manager", "Analyst", "Designer", "Lawyer", "Retired"],
        size=n,
        p=[0.18, 0.08, 0.10, 0.12, 0.12, 0.14, 0.10, 0.07, 0.05, 0.04],
    )

    membership_types = np.random.choice(
        ["Gold", "Silver", "Bronze", "Platinum"],
        size=n,
        p=[0.20, 0.30, 0.35, 0.15],
    )

    previous_purchase_amount = np.clip(
        (spending_score / 100) * annual_income * 0.15
        + np.random.normal(0, 1500, n),
        100,
        50000,
    ).astype(int)

    online_visits = np.clip(
        np.random.poisson(12, n), 1, 50
    )

    satisfaction_score = np.clip(
        np.random.normal(3.5, 1.0, n), 1.0, 5.0
    ).round(1)

    df = pd.DataFrame(
        {
            "CustomerID": customer_ids,
            "Gender": genders,
            "Age": ages,
            "Annual_Income": annual_income,
            "Spending_Score": spending_score,
            "Purchase_Frequency": purchase_frequency,
            "City": cities,
            "Occupation": occupations,
            "Membership_Type": membership_types,
            "Previous_Purchase_Amount": previous_purchase_amount,
            "Online_Visits": online_visits,
            "Satisfaction_Score": satisfaction_score,
        }
    )

    return df


if __name__ == "__main__":
    out_path = os.path.join(os.path.dirname(__file__), "customer_data.csv")
    df = generate_customer_data(500)
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} customer records -> {out_path}")
