import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('data/retail_sales_dataset.csv')
model = joblib.load('Workflow-CI/outputs/rf_model.pkl')

print('Dataset info:')
print(f'Total rows: {len(df)}')
print(f'Average Total Amount: {df["Total Amount"].mean():.2f}')
print(f'Median Total Amount: {df["Total Amount"].median():.2f}')
print(f'Max Total Amount: {df["Total Amount"].max()}')
print(f'Min Total Amount: {df["Total Amount"].min()}')

print('\n' + '='*70)
print('Top 10 HIGH VALUE transactions in dataset:')
print('='*70)

top = df.nlargest(10, 'Total Amount')
num_cols = ["Age", "Quantity", "Price per Unit"]
scaler = StandardScaler()
scaler.fit(df[num_cols].dropna())

date_numeric = (pd.Timestamp("2023-08-16") - pd.Timestamp("1970-01-01")).days

for idx, row in top.iterrows():
    print(f'\n{row["Gender"]:6s} Age:{row["Age"]:2d} {row["Product Category"]:12s} Qty:{row["Quantity"]:2d} Price:{row["Price per Unit"]:5d} Total:{row["Total Amount"]:6.0f}')
    
    # Test prediction for this row
    inp = pd.DataFrame([{
        "Transaction ID": float(row["Transaction ID"]),
        "Date": float(date_numeric),
        "Customer ID": 9999.0,
        "Gender": 1.0 if row["Gender"] == "Female" else 0.0,
        "Age": float(row["Age"]),
        "Product Category": {"Beauty": 0, "Clothing": 1, "Electronics": 2, "Home": 3, "Sports": 4}.get(row["Product Category"], 0),
        "Quantity": float(row["Quantity"]),
        "Price per Unit": float(row["Price per Unit"])
    }])
    
    inp[num_cols] = scaler.transform(inp[num_cols])
    pred = model.predict(inp)[0]
    print(f'  MODEL PREDICTION: {"HIGH VALUE ✅" if pred == 1 else "LOW VALUE ❌"}')
