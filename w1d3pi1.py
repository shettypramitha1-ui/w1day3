"""
W1D3: Data Loading, Cleaning & Inspection
Stack: NumPy, Pandas, Scikit-Learn
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. DATA LOADING
try:
    df = pd.read_csv("customers.csv")
    print("Loaded customers.csv")
except FileNotFoundError:
    print("customers.csv not found, using sample data")
    data = {
        "user_id": [1, 2, 3, 4, 5],
        "tenure": [12, 24, None, 6, 48],
        "MonthlyCharges": [70.5, 85.0, 55.2, None, 90.0],
        "Contract": ["Month-to-month", "One year", "Two year", "Month-to-month", None],
        "Churn": ["No", "Yes", "No", "Yes", "No"]
    }
    df = pd.DataFrame(data)

# 2. INSPECTION
print("\n--- SHAPE ---")
print(df.shape)

print("\n--- INFO ---")
print(df.info())

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DESCRIBE ---")
print(df.describe(include="all"))

# NumPy demo
arr = np.array(df["tenure"].fillna(0))
print("\nNumPy mean tenure:", np.mean(arr))
print("NumPy max tenure:", np.max(arr))

# 3. CLEANING
num_cols = ["tenure", "MonthlyCharges"]
imputer = SimpleImputer(strategy="median")
df[num_cols] = imputer.fit_transform(df[num_cols])

df["Contract"] = df["Contract"].fillna(df["Contract"].mode()[0])
df = df.drop_duplicates()
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

scaler = StandardScaler()
df[["tenure_scaled", "MonthlyCharges_scaled"]] = scaler.fit_transform(df[num_cols])

print("\n--- CLEANED DATA ---")
print(df.head())
print("\nMissing after cleaning:")
print(df.isnull().sum())
print("\nCleaning Done! Final shape:", df.shape)

df.to_csv("customers_cleaned.csv", index=False)
print("Saved as customers_cleaned.csv")