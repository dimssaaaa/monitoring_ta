import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Load model and data
model = joblib.load('Workflow-CI/outputs/rf_model.pkl')
df = pd.read_csv('data/retail_sales_dataset.csv')

# Prepare scaler
num_cols = ["Age", "Quantity", "Price per Unit"]
scaler = StandardScaler()
df_clean = df[num_cols].dropna()
scaler.fit(df_clean)

# Example 1: Beauty product
print("=" * 60)
print("CONTOH PREDIKSI 1: Beauty Product")
print("=" * 60)

date_timestamp = pd.Timestamp("2023-08-16")
date_numeric = (date_timestamp - pd.Timestamp("1970-01-01")).days

input1 = pd.DataFrame([{
    "Transaction ID": 9999.0,
    "Date": float(date_numeric),
    "Customer ID": 9999.0,
    "Gender": 0.0,  # Male
    "Age": 30.0,
    "Product Category": 0.0,  # Beauty
    "Quantity": 5.0,
    "Price per Unit": 500.0
}])

# Scale
input1[num_cols] = scaler.transform(input1[num_cols])
pred1 = model.predict(input1)[0]
proba1 = model.predict_proba(input1)[0] if hasattr(model, 'predict_proba') else None

print(f"Input:")
print(f"  Gender: Male, Age: 30, Product: Beauty")
print(f"  Quantity: 5, Price per Unit: 500")
print(f"  Date: 2023-08-16")
print(f"\nPrediksi: {'HIGH VALUE' if pred1 == 1 else 'LOW VALUE'}")
if proba1 is not None and len(proba1) > 1:
    print(f"Probability Low Value: {proba1[0]:.2%}")
    print(f"Probability High Value: {proba1[1]:.2%}")

# Example 2: Electronics
print("\n" + "=" * 60)
print("CONTOH PREDIKSI 2: Electronics")
print("=" * 60)

input2 = pd.DataFrame([{
    "Transaction ID": 9999.0,
    "Date": float(date_numeric),
    "Customer ID": 9999.0,
    "Gender": 1.0,  # Female
    "Age": 45.0,
    "Product Category": 2.0,  # Electronics
    "Quantity": 2.0,
    "Price per Unit": 2500.0
}])

input2[num_cols] = scaler.transform(input2[num_cols])
pred2 = model.predict(input2)[0]
proba2 = model.predict_proba(input2)[0] if hasattr(model, 'predict_proba') else None

print(f"Input:")
print(f"  Gender: Female, Age: 45, Product: Electronics")
print(f"  Quantity: 2, Price per Unit: 2500")
print(f"  Date: 2023-08-16")
print(f"\nPrediksi: {'HIGH VALUE' if pred2 == 1 else 'LOW VALUE'}")
if proba2 is not None and len(proba2) > 1:
    print(f"Probability Low Value: {proba2[0]:.2%}")
    print(f"Probability High Value: {proba2[1]:.2%}")

# Example 3: Clothing
print("\n" + "=" * 60)
print("CONTOH PREDIKSI 3: Clothing Quantity Tinggi")
print("=" * 60)

input3 = pd.DataFrame([{
    "Transaction ID": 9999.0,
    "Date": float(date_numeric),
    "Customer ID": 9999.0,
    "Gender": 0.0,  # Male
    "Age": 35.0,
    "Product Category": 1.0,  # Clothing
    "Quantity": 20.0,
    "Price per Unit": 750.0
}])

input3[num_cols] = scaler.transform(input3[num_cols])
pred3 = model.predict(input3)[0]
proba3 = model.predict_proba(input3)[0] if hasattr(model, 'predict_proba') else None

print(f"Input:")
print(f"  Gender: Male, Age: 35, Product: Clothing")
print(f"  Quantity: 20, Price per Unit: 750")
print(f"  Date: 2023-08-16")
print(f"\nPrediksi: {'HIGH VALUE' if pred3 == 1 else 'LOW VALUE'}")
if proba3 is not None and len(proba3) > 1:
    print(f"Probability Low Value: {proba3[0]:.2%}")
    print(f"Probability High Value: {proba3[1]:.2%}")

print("\n" + "=" * 60)
