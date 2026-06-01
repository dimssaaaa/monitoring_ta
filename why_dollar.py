"""
PENJELASAN: Mengapa Berubah dari PERSEN (%) ke DOLLAR ($)
"""

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("INVESTIGASI: Apa Sebenarnya Output Model?")
print("=" * 80)

model = joblib.load('Workflow-CI/outputs/rf_model.pkl')
df = pd.read_csv('data/retail_sales_dataset.csv')

num_cols = ["Age", "Quantity", "Price per Unit"]
scaler = StandardScaler()
scaler.fit(df[num_cols].dropna())

date_numeric = (pd.Timestamp("2023-08-16") - pd.Timestamp("1970-01-01")).days

# Test prediction
inp = pd.DataFrame([{
    "Transaction ID": 9999.0,
    "Date": float(date_numeric),
    "Customer ID": 9999.0,
    "Gender": 0.0,
    "Age": 30.0,
    "Product Category": 0.0,
    "Quantity": 5.0,
    "Price per Unit": 500.0
}])

inp[num_cols] = scaler.transform(inp[num_cols])
inp = inp[['Transaction ID', 'Date', 'Customer ID', 'Gender', 'Age', 'Product Category', 'Quantity', 'Price per Unit']]

pred = model.predict(inp)

print("\n🔍 APA YANG MODEL RETURN?")
print(f"   Model.predict(input) = {pred}")
print(f"   Type: {type(pred[0])}")
print(f"   Value: {pred[0]}")

print("\n❓ APAKAH INI PERSEN (%) ?")
print(f"   Jika percentage: 50% berarti probabilitas")
print(f"   Tapi Regressor TIDAK ada predict_proba() ❌")
print(f"   Jadi BUKAN percentage!")

print("\n✅ APAKAH INI DOLLAR ($) ?")
print(f"   MODEL ADALAH REGRESSOR")
print(f"   Output regressor: NILAI PREDIKSI (continuous)")
print(f"   Dataset punya kolom 'Total Amount' dalam DOLLAR ($)")
print(f"   Contoh dalam dataset:")

print("\n   Dataset Sample:")
sample = df[['Gender', 'Age', 'Product Category', 'Quantity', 'Price per Unit', 'Total Amount']].head(5)
for idx, row in sample.iterrows():
    print(f"      {row['Gender']:6s} Age:{row['Age']:2d} ${row['Price per Unit']:4d} × {row['Quantity']:2d} = ${row['Total Amount']:6.0f}")

print("\n" + "=" * 80)
print("KESIMPULAN")
print("=" * 80)

print(f"""
╔════════════════════════════════════════════════════════════════════════════╗
║                                                                            ║
║  AWALNYA (Salah):                                                         ║
║  └─ Interpreted output 50 sebagai PERCENTAGE → 50%                        ║
║  └─ Tapi Regressor TIDAK punya probability!                              ║
║                                                                            ║
║  SEKARANG (Benar):                                                        ║
║  └─ Output 50 adalah NILAI PREDIKSI → $50.00                            ║
║  └─ Satuan: DOLLAR (sama seperti dataset)                               ║
║  └─ Ini adalah predicted "Total Amount" dari transaksi!                  ║
║                                                                            ║
╚════════════════════════════════════════════════════════════════════════════╝
""")

print("\nBUKTI: Cek nilai actual vs predicted di dataset:")
print("-" * 80)

# Compare predicted vs actual for first few rows
for idx in range(5):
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
    
    print(f"Row {idx+1}: Actual=${actual_val:6.0f} | Predicted=${pred_val:6.0f} | Diff=${abs(actual_val-pred_val):6.0f}")

print("\n💡 KESIMPULAN AKHIR:")
print("""
Model adalah SALES VALUE PREDICTOR
  Input: (Gender, Age, Product, Qty, Price)
  Output: PREDICTED TOTAL AMOUNT dalam DOLLAR ($)
  
Bukan classifier dengan percentage!
Bukan probability!
  
INILAH mengapa berubah dari % menjadi $
""")
