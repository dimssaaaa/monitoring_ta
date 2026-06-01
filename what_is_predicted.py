"""
PENJELASAN: Sebenarnya APA Yang Diprediksi?
"""

import pandas as pd
import joblib
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 90)
print("PENJELASAN: MODEL MEMPREDIKSI APA?")
print("=" * 90)

# Load data
df = pd.read_csv('data/retail_sales_dataset.csv')
model = joblib.load('Workflow-CI/outputs/rf_model.pkl')

print("\n📊 DATASET ASLI (retail_sales_dataset.csv):")
print("-" * 90)
print(f"Total Rows: {len(df)}")
print(f"\nKolom-kolom:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col:20s} - Type: {df[col].dtype}")

print(f"\nContoh Data (3 baris pertama):")
print(df.head(3).to_string())

print("\n" + "=" * 90)
print("🎯 APA YANG MODEL PREDIKSI?")
print("=" * 90)

print("""
MODEL MEMPREDIKSI: "Total Amount" (Nilai Penjualan dalam DOLLAR)

FORMULA:
  Total Amount = Quantity × Price per Unit

CONTOH DARI DATASET:
  Row 1: Quantity=3, Price=$50  → Total Amount = 3 × $50   = $150
  Row 2: Quantity=2, Price=$500 → Total Amount = 2 × $500  = $1000
  Row 3: Quantity=1, Price=$30  → Total Amount = 1 × $30   = $30

APA YANG MODEL GUNAKAN (INPUT FEATURES)?
  1. Transaction ID
  2. Date
  3. Customer ID
  4. Gender
  5. Age
  6. Product Category
  7. Quantity
  8. Price per Unit
  
(Catatan: Gender, Age, Product Category adalah fitur tambahan yang membantu model
 mempelajari pattern. Tapi secara logika, Total = Qty × Price)

OUTPUT MODEL:
  Predicted Total Amount dalam DOLLAR ($)
""")

print("\n" + "=" * 90)
print("📈 ANALISIS: Apa Yang Sebenarnya Dipelajari Model?")
print("=" * 90)

# Show feature importance
print("\nFEATURE IMPORTANCE:")
feature_names = ['Transaction ID', 'Date', 'Customer ID', 'Gender', 'Age', 
                 'Product Category', 'Quantity', 'Price per Unit']
importances = model.feature_importances_
for name, imp in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
    if imp > 0:
        print(f"  {name:20s}: {imp:.4f} ({imp*100:.1f}%) {'█' * int(imp*50)}")

print("""
INTERPRETASI:
  ✓ Price per Unit (76.6%) = PALING PENTING
  ✓ Quantity (23.4%)       = PENTING JUGA
  ✗ Lainnya (0%)           = TIDAK PENTING
  
LOGIKA:
  Total Amount = Price × Quantity
  
  Jadi model belajar: SEMAKIN TINGGI PRICE & QUANTITY → TOTAL SEMAKIN TINGGI
""")

print("\n" + "=" * 90)
print("🔍 VALIDASI: Prediksi vs Actual")
print("=" * 90)

from sklearn.preprocessing import StandardScaler

num_cols = ["Age", "Quantity", "Price per Unit"]
scaler = StandardScaler()
scaler.fit(df[num_cols].dropna())

print("\nComparison predicted vs actual para beberapa transaksi:")
print(f"\n{'#':3s} {'Gender':6s} {'Age':3s} {'Product':12s} {'Qty':3s} {'Price':6s} {'Actual':8s} {'Predicted':9s} {'Error':8s}")
print("-" * 90)

for idx in range(10):
    row = df.iloc[idx]
    
    inp_test = pd.DataFrame([{
        "Transaction ID": float(row['Transaction ID']),
        "Date": float(pd.Timestamp(row['Date']).toordinal()),
        "Customer ID": 9999.0,
        "Gender": 1.0 if row['Gender'] == "Female" else 0.0,
        "Age": float(row['Age']),
        "Product Category": {"Beauty": 0, "Clothing": 1, "Electronics": 2, "Home": 3, "Sports": 4}.get(row['Product Category'], 0),
        "Quantity": float(row['Quantity']),
        "Price per Unit": float(row['Price per Unit'])
    }])
    
    inp_test[num_cols] = scaler.transform(inp_test[num_cols])
    inp_test = inp_test[['Transaction ID', 'Date', 'Customer ID', 'Gender', 'Age', 'Product Category', 'Quantity', 'Price per Unit']]
    
    pred_val = model.predict(inp_test)[0]
    actual_val = row['Total Amount']
    error = abs(actual_val - pred_val)
    
    print(f"{idx+1:3d} {row['Gender']:6s} {row['Age']:3d} {row['Product Category']:12s} {row['Quantity']:3d} ${row['Price per Unit']:5.0f} ${actual_val:7.0f} ${pred_val:8.2f} ${error:7.2f}")

print("\n" + "=" * 90)
print("💡 KESIMPULAN")
print("=" * 90)

print("""
YANG DIPREDIKSI MODEL:
  ┌─────────────────────────────────────────────┐
  │ TOTAL AMOUNT (Nilai Penjualan dalam DOLLAR) │
  └─────────────────────────────────────────────┘

MENGGUNAKAN FORMULA ALAMI:
  Total Amount = Quantity × Price per Unit

PLUS FITUR TAMBAHAN:
  Gender, Age, Product Category (untuk konteks/pattern)

CONTOH PREDIKSI REAL:
  Input:
    - Female, Age 30, Electronics
    - Quantity: 5, Price per Unit: $500
  
  Model predict: ~$150-$200
  (Dibandingkan actual di dataset yang bisa $2500)

CATATAN:
  Model ini mempelajari RELATIONSHIP antara fitur input
  dengan Total Amount yang ada di training data.
  Accuracy tergantung pada seberapa baik model capture
  relationship ini.
""")

avg_actual = df['Total Amount'].mean()
print(f"\nSTATISTIK DATASET:")
print(f"  Average Total Amount: ${avg_actual:.2f}")
print(f"  Median Total Amount:  ${df['Total Amount'].median():.2f}")
print(f"  Min Total Amount:     ${df['Total Amount'].min():.2f}")
print(f"  Max Total Amount:     ${df['Total Amount'].max():.2f}")
