import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

model = joblib.load('Workflow-CI/outputs/rf_model.pkl')
df = pd.read_csv('data/retail_sales_dataset.csv')

num_cols = ["Age", "Quantity", "Price per Unit"]
scaler = StandardScaler()
scaler.fit(df[num_cols].dropna())

date_numeric = (pd.Timestamp("2023-08-16") - pd.Timestamp("1970-01-01")).days

# Try high value combinations
test_cases = [
    {"Gender": 1, "Age": 50, "Product": 2, "Qty": 15, "Price": 5000, "Desc": "Female, Electronics, Qty tinggi"},
    {"Gender": 0, "Age": 60, "Product": 4, "Qty": 25, "Price": 1000, "Desc": "Male, Sports, Qty sangat tinggi"},
    {"Gender": 1, "Age": 40, "Product": 3, "Qty": 30, "Price": 2000, "Desc": "Female, Home, Qty max, Price tinggi"},
    {"Gender": 0, "Age": 55, "Product": 2, "Qty": 50, "Price": 3000, "Desc": "Male, Electronics, Qty max, Price tinggi"},
]

print("Testing combinations for HIGH VALUE:\n")
for case in test_cases:
    inp = pd.DataFrame([{
        "Transaction ID": 9999.0,
        "Date": float(date_numeric),
        "Customer ID": 9999.0,
        "Gender": float(case["Gender"]),
        "Age": float(case["Age"]),
        "Product Category": float(case["Product"]),
        "Quantity": float(case["Qty"]),
        "Price per Unit": float(case["Price"])
    }])
    inp[num_cols] = scaler.transform(inp[num_cols])
    pred = model.predict(inp)[0]
    proba = model.predict_proba(inp)[0] if hasattr(model, 'predict_proba') else None
    result = "✅ HIGH VALUE" if pred == 1 else "❌ LOW VALUE"
    print(f"{result}: {case['Desc']}")
    if proba is not None and len(proba) > 1:
        print(f"        Probability: Low {proba[0]:.1%} | High {proba[1]:.1%}\n")
