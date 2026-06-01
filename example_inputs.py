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

# Test various combinations
test_cases = [
    {"Gender": "Male", "Gender_code": 0, "Age": 25, "Product": "Beauty", "Product_code": 0, "Qty": 1, "Price": 50, "Desc": "Low: Young Male, Beauty, Low Qty/Price"},
    {"Gender": "Male", "Gender_code": 0, "Age": 25, "Product": "Clothing", "Product_code": 1, "Qty": 2, "Price": 100, "Desc": "Low: Young Male, Clothing, Low Qty/Price"},
    {"Gender": "Female", "Gender_code": 1, "Age": 20, "Product": "Home", "Product_code": 3, "Qty": 1, "Price": 50, "Desc": "Low: Young Female, Home, Low Qty/Price"},
    {"Gender": "Male", "Gender_code": 0, "Age": 60, "Product": "Electronics", "Product_code": 2, "Qty": 4, "Price": 500, "Desc": "Mid: Senior Male, Electronics, Medium Qty/Price"},
    {"Gender": "Female", "Gender_code": 1, "Age": 50, "Product": "Electronics", "Product_code": 2, "Qty": 4, "Price": 500, "Desc": "Mid: Senior Female, Electronics, Medium Qty/Price"},
    {"Gender": "Male", "Gender_code": 0, "Age": 40, "Product": "Electronics", "Product_code": 2, "Qty": 4, "Price": 1000, "Desc": "High: Mid-age Male, Electronics, High Qty/Price"},
    {"Gender": "Female", "Gender_code": 1, "Age": 45, "Product": "Electronics", "Product_code": 2, "Qty": 5, "Price": 1200, "Desc": "High: Mid-age Female, Electronics, High Qty/Price"},
    {"Gender": "Male", "Gender_code": 0, "Age": 35, "Product": "Sports", "Product_code": 4, "Qty": 10, "Price": 500, "Desc": "High: Adult Male, Sports, High Qty"},
    {"Gender": "Female", "Gender_code": 1, "Age": 38, "Product": "Clothing", "Product_code": 1, "Qty": 20, "Price": 300, "Desc": "High: Adult Female, Clothing, Very High Qty"},
]

print("=" * 90)
print("CONTOH INPUT UNTUK LOW VALUE vs HIGH VALUE")
print("=" * 90)

low_value_examples = []
high_value_examples = []

for case in test_cases:
    inp = pd.DataFrame([{
        "Transaction ID": 9999.0,
        "Date": float(date_numeric),
        "Customer ID": 9999.0,
        "Gender": float(case["Gender_code"]),
        "Age": float(case["Age"]),
        "Product Category": float(case["Product_code"]),
        "Quantity": float(case["Qty"]),
        "Price per Unit": float(case["Price"])
    }])
    
    inp[num_cols] = scaler.transform(inp[num_cols])
    pred = model.predict(inp)[0]
    is_high = pred >= THRESHOLD
    
    result_marker = "✅ HIGH VALUE" if is_high else "❌ LOW VALUE"
    print(f"\n{result_marker}")
    print(f"  {case['Desc']}")
    print(f"  Input: Gender={case['Gender']:6s} Age={case['Age']:2d} {case['Product']:12s} Qty={case['Qty']:2d} Price=${case['Price']:4d}")
    print(f"  Prediksi: ${pred:.2f} ({'TINGGI' if is_high else 'RENDAH'} dari threshold ${THRESHOLD:.2f})")
    
    if is_high:
        high_value_examples.append(case)
    else:
        low_value_examples.append(case)

print("\n" + "=" * 90)
print("RINGKASAN CONTOH UNTUK DASHBOARD")
print("=" * 90)

if low_value_examples:
    print("\n🔴 CONTOH LOW VALUE (gunakan di form untuk test):")
    ex = low_value_examples[0]
    print(f"   Gender: {ex['Gender']}")
    print(f"   Age: {ex['Age']}")
    print(f"   Product Category: {ex['Product']}")
    print(f"   Quantity: {ex['Qty']}")
    print(f"   Price per Unit: {ex['Price']}")

if high_value_examples:
    print("\n🟢 CONTOH HIGH VALUE (gunakan di form untuk test):")
    ex = high_value_examples[-1]  # Get last one (highest value)
    print(f"   Gender: {ex['Gender']}")
    print(f"   Age: {ex['Age']}")
    print(f"   Product Category: {ex['Product']}")
    print(f"   Quantity: {ex['Qty']}")
    print(f"   Price per Unit: {ex['Price']}")
