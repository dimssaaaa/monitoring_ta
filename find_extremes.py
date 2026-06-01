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
THRESHOLD = 135.0

print("Testing dengan kombinasi EKSTREM:\n")

# More extreme combinations
extreme_cases = [
    {"Gender": 0, "Age": 18, "Product": 0, "Qty": 1, "Price": 30},
    {"Gender": 1, "Age": 80, "Product": 4, "Qty": 100, "Price": 5000},
    {"Gender": 0, "Age": 100, "Product": 2, "Qty": 100, "Price": 5000},
    {"Gender": 1, "Age": 100, "Product": 2, "Qty": 100, "Price": 10000},
]

max_pred_value = None
max_pred_case = None
min_pred_value = None
min_pred_case = None

for case in extreme_cases:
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
    
    gender_name = "Female" if case["Gender"] == 1 else "Male"
    product_name = ["Beauty", "Clothing", "Electronics", "Home", "Sports"][int(case["Product"])]
    
    print(f"Gender={gender_name} Age={case['Age']:3d} {product_name:12s} Qty={case['Qty']:3d} Price=${case['Price']:5d} -> ${pred:.2f}")
    
    if max_pred_value is None or pred > max_pred_value:
        max_pred_value = pred
        max_pred_case = case
    if min_pred_value is None or pred < min_pred_value:
        min_pred_value = pred
        min_pred_case = case

print(f"\n{'='*60}")
print(f"Min Prediction: ${min_pred_value:.2f}")
print(f"Max Prediction: ${max_pred_value:.2f}")
print(f"Threshold: ${THRESHOLD:.2f}")
print(f"Range: ${min_pred_value:.2f} - ${max_pred_value:.2f}")

if max_pred_value >= THRESHOLD:
    print(f"\n✅ FOUND HIGH VALUE! Use this input:")
    print(f"   Max prediction case")
else:
    print(f"\n⚠️  All predictions are BELOW threshold (${THRESHOLD:.2f})")
    print(f"   This model tends to predict LOW VALUES")
    print(f"   Use min prediction for LOW VALUE example: ${min_pred_value:.2f}")
    print(f"   Use max prediction for COMPARISON: ${max_pred_value:.2f}")
