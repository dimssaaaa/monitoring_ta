"""
PERBEDAAN RANDOM FOREST
"""

print("=" * 80)
print("PERBEDAAN RANDOM FOREST CLASSIFIER vs REGRESSOR")
print("=" * 80)

comparison = {
    "Aspek": [
        "Tujuan",
        "Output Type",
        "Range Nilai",
        "Method Akhir",
        "Use Case",
        "Contoh Output",
        "Threshold Needed?",
        "Probability"
    ],
    "Random Forest Classifier": [
        "Klasifikasi (Kategori)",
        "Diskrit (0, 1, 2, ...)",
        "Class labels saja",
        "Majority voting dari trees",
        "Prediksi kategori/kelas",
        "[0] atau [1] atau [2]",
        "❌ Tidak perlu (sudah kelas)",
        "✅ Ada predict_proba()"
    ],
    "Random Forest Regressor": [
        "Regresi (Nilai Kontinyu)",
        "Kontinyu (real numbers)",
        "Angka desimal (25.5, 135.2, dll)",
        "Average/Mean dari trees",
        "Prediksi nilai/harga/angka",
        "25.0 atau 135.2 atau 200.5",
        "✅ Perlu untuk klasifikasi",
        "❌ Tidak ada predict_proba()"
    ]
}

# Print table
print("\n")
for i, aspek in enumerate(comparison["Aspek"]):
    print(f"{aspek:25s} | {comparison['Random Forest Classifier'][i]:30s} | {comparison['Random Forest Regressor'][i]}")
    print("-" * 80)

print("\n" + "=" * 80)
print("VISUALISASI PERBEDAAN")
print("=" * 80)

print("""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    RANDOM FOREST CLASSIFIER                                  ║
║  Input: (Age, Price, Qty, Gender, etc)                                      ║
║  Output: KELAS (0=LOW, 1=HIGH) ← DISKRIT                                    ║
║  ┌─────────────────────────────────────────────────────────────┐            ║
║  │ Tree 1 → 0 (LOW)     │ Voting: 0, 0, 1, 0, 1, ...          │            ║
║  │ Tree 2 → 0 (LOW)     │ Mayoritas vote → KELAS FINAL        │            ║
║  │ Tree 3 → 1 (HIGH)    │ e.g., 70% vote class 0 → 0 (LOW)   │            ║
║  │ ...                  │                                      │            ║
║  │ Tree 100 → 1 (HIGH)  │ JUGA ada predict_proba():           │            ║
║  └─────────────────────┘ [0.70, 0.30] ← probabilities        ║
║                                                                 ║
║  Use Case: HIGH/LOW classification, YES/NO, SPAM/NOT SPAM    ║
╚══════════════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════════════╗
║                    RANDOM FOREST REGRESSOR                                   ║
║  Input: (Age, Price, Qty, Gender, etc)                                      ║
║  Output: NILAI ($25, $135.2, $200) ← KONTINYU                               ║
║  ┌─────────────────────────────────────────────────────────────┐            ║
║  │ Tree 1 → $45       │ Average: ($45+$52+$48+...+$50)/100    │            ║
║  │ Tree 2 → $52       │ = $49.5 ← PREDIKSI NILAI              │            ║
║  │ Tree 3 → $48       │                                        │            ║
║  │ ...                │ NO predict_proba() ← karena bukan      │            ║
║  │ Tree 100 → $50     │ kelas, tapi nilai kontinyu!           │            ║
║  └─────────────────────┘                                        ║
║                                                                 ║
║  Use Case: Prediksi HARGA, NILAI, JUMLAH, RATING              ║
╚══════════════════════════════════════════════════════════════════════════════╝
""")

print("\n" + "=" * 80)
print("DALAM PROJECT INI: MENGGUNAKAN REGRESSOR ✓")
print("=" * 80)
print("""
✓ Output Regressor: Prediksi nilai penjualan ($25 - $200+)
✓ Threshold diterapkan SETELAH prediksi: jika ≥ $135 → HIGH VALUE
✓ Fleksibel: bisa pakai threshold berbeda sesuai kebutuhan

Contoh:
  Model predict: $150
  Threshold: $135
  Klasifikasi: $150 ≥ $135 → HIGH VALUE ✓
  
  ---
  Model predict: $100
  Threshold: $135
  Klasifikasi: $100 < $135 → LOW VALUE ✓
""")

print("\n" + "=" * 80)
print("RANDOM FOREST LAINNYA (Variasi)")
print("=" * 80)
print("""
1. RandomForestClassifier
   - Untuk klasifikasi (kategorik)
   - Output: class label
   - Ada predict_proba()

2. RandomForestRegressor ← YANG DIPAKAI PROJECT INI ✓
   - Untuk regresi (kontinyu)
   - Output: nilai real
   - Tidak ada predict_proba()

3. Gradient Boosting (GradientBoostingRegressor/Classifier)
   - Sequential trees (bukan parallel)
   - Lebih lambat tapi akurat
   - Better untuk data kompleks

4. Extra Trees (ExtraTreesRegressor/Classifier)
   - Split threshold random
   - Lebih cepat, variance lebih rendah
   - Tapi slight bias yang lebih tinggi

5. Voting/Stacking Ensemble
   - Kombinasi multiple models
   - Akurasi lebih tinggi
   - Training lebih lambat
""")

print("\n" + "=" * 80)
print("RINGKASAN")
print("=" * 80)
print("""
RANDOM FOREST "BIASA" (Classifier): 
  Input → [Trees] → Voting → KELAS (0, 1, 2, ...) + Probability
  
PROJECT INI (Regressor):
  Input → [Trees] → Average → NILAI ($25, $135.2, $200, ...) 
                → Apply Threshold → KELAS (HIGH/LOW)

Keuntungan Regressor untuk project ini:
  ✓ Lebih fleksibel (nilai asli bisa dilihat)
  ✓ Mudah ubah threshold sesuai kebutuhan bisnis
  ✓ Bisa track trend nilai (naik/turun)
  ✓ Interpretable: berapa nilai yang diprediksi?
""")
