import streamlit as st
import pandas as pd
import joblib
import os
import time
import gc as python_gc  # Modul GC bawaan Python untuk membaca statistik garbage collector
from prometheus_client import (
    Counter, Histogram, Gauge,
    CollectorRegistry,
    start_http_server
)
from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────
# Prometheus Metrics (cached to avoid duplicate registration on hot-reload)
# Menggunakan CollectorRegistry CUSTOM (bukan global REGISTRY) agar aman
# saat Streamlit Cloud me-restart atau hot-reload: registry baru = tidak ada konflik
# ─────────────────────────────────────────────
@st.cache_resource
def create_metrics():
    # Registry baru setiap cache miss — tidak pernah bentrok dengan sesi sebelumnya
    registry = CollectorRegistry()

    prediction_total      = Counter("prediction_total",              "Total number of predictions made",             registry=registry)
    high_value_total      = Counter("prediction_high_value_total",   "Total High Value predictions",                 registry=registry)
    low_value_total       = Counter("prediction_low_value_total",    "Total Low Value predictions",                  registry=registry)
    prediction_latency    = Histogram("prediction_latency_seconds",  "Prediction latency in seconds",
                                      buckets=[.001, .005, .01, .025, .05, .1, .25, .5, 1.0],
                                      registry=registry)
    last_latency          = Gauge("prediction_last_latency_seconds", "Last recorded prediction latency",            registry=registry)
    model_accuracy        = Gauge("model_accuracy",                  "Loaded model training accuracy",              registry=registry)
    app_requests          = Counter("app_requests_total",            "Total Streamlit app page loads",              registry=registry)
    # --- Inference specific metrics ---
    inference_total       = Counter("inference_requests_total",      "Total inference API calls",                   registry=registry)
    inference_errors      = Counter("inference_errors_total",        "Total failed inference calls",                registry=registry)
    inference_latency     = Histogram("inference_latency_seconds",   "End-to-end inference latency",
                                      buckets=[.001, .005, .01, .025, .05, .1, .25, .5, 1.0],
                                      registry=registry)
    # --- Model quality metrics ---
    model_confidence_high = Gauge("model_confidence_high_value",     "Last prediction confidence for High Value class", registry=registry)
    model_confidence_low  = Gauge("model_confidence_low_value",      "Last prediction confidence for Low Value class",  registry=registry)
    # --- GC Metrics (dibaca dari modul gc Python, di-push via Pushgateway) ---
    # Menggunakan Gauge berlabel 'generation' (0, 1, 2) — meniru format asli prometheus_client
    gc_objects_collected   = Gauge("python_gc_objects_collected_total",
                                   "Total objects collected by Python GC per generation",
                                   ["generation"], registry=registry)
    gc_objects_uncollect   = Gauge("python_gc_objects_uncollectable_total",
                                   "Total uncollectable objects found by Python GC per generation",
                                   ["generation"], registry=registry)
    gc_collections         = Gauge("python_gc_collections_total",
                                   "Total number of GC collection runs per generation",
                                   ["generation"], registry=registry)
    return (
        registry,
        prediction_total, high_value_total, low_value_total,
        prediction_latency, last_latency, model_accuracy, app_requests,
        inference_total, inference_errors, inference_latency,
        model_confidence_high, model_confidence_low,
        gc_objects_collected, gc_objects_uncollect, gc_collections
    )

(
    METRICS_REGISTRY,
    PREDICTION_TOTAL, HIGH_VALUE_TOTAL, LOW_VALUE_TOTAL,
    PREDICTION_LATENCY, LAST_LATENCY, MODEL_ACCURACY, APP_REQUESTS,
    INFERENCE_TOTAL, INFERENCE_ERRORS, INFERENCE_LATENCY,
    MODEL_CONFIDENCE_HIGH, MODEL_CONFIDENCE_LOW,
    GC_OBJECTS_COLLECTED, GC_OBJECTS_UNCOLLECT, GC_COLLECTIONS
) = create_metrics()

# ─────────────────────────────────────────────
# Start Prometheus HTTP Server (Pull Mode — port 8000)
# Dilindungi session_state agar tidak restart setiap Streamlit hot-reload
# ─────────────────────────────────────────────
if not st.session_state.get("prometheus_server_started", False):
    try:
        start_http_server(8000, registry=METRICS_REGISTRY)
        st.session_state["prometheus_server_started"] = True
    except OSError:
        # Port sudah dipakai — server sudah jalan dari sesi sebelumnya
        st.session_state["prometheus_server_started"] = True

def update_gc_metrics():
    """Baca statistik GC Python secara real-time lalu update Gauge metrics.
    gc.get_stats() mengembalikan list 3 dict (untuk generasi 0, 1, 2):
      [{'collections': N, 'collected': N, 'uncollectable': N}, ...]
    """
    stats = python_gc.get_stats()  # Snapshot GC saat ini
    for gen, stat in enumerate(stats):
        GC_OBJECTS_COLLECTED.labels(generation=str(gen)).set(stat["collected"])
        GC_OBJECTS_UNCOLLECT.labels(generation=str(gen)).set(stat["uncollectable"])
        GC_COLLECTIONS.labels(generation=str(gen)).set(stat["collections"])

# For a pull-based Prometheus setup we only update GC metrics so the local
# Prometheus server can scrape them from the metrics HTTP endpoint.
def update_metrics_for_scrape():
    """Refresh runtime-derived metrics so Prometheus scrape shows recent values."""
    update_gc_metrics()

# ─────────────────────────────────────────────
# Load Model & Accuracy
# ─────────────────────────────────────────────
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..", "Workflow-CI", "outputs", "rf_model.pkl"
)

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

@st.cache_resource
def get_fitted_scaler():
    """Builds a StandardScaler fitted to historical data so user inputs are scaled like during training"""
    DATA_PATH_RAW = os.path.join(os.path.dirname(__file__), "..", "data", "retail_sales_dataset.csv")
    if os.path.exists(DATA_PATH_RAW):
        df = pd.read_csv(DATA_PATH_RAW)
        df.dropna(inplace=True)
        
        num_cols = ["Age", "Quantity", "Price per Unit"]
        scaler = StandardScaler()
        # Clean dataframe to make sure columns exist
        df_num = df[[c for c in num_cols if c in df.columns]]
        if not df_num.empty:
            scaler.fit(df_num)
            return scaler
    return None

model = load_model()
scaler = get_fitted_scaler()

# Set statis untuk simulasi akurasi model dari data testing sebelumnya
MODEL_ACCURACY.set(0.986)

# ─────────────────────────────────────────────
# App Layout
# ─────────────────────────────────────────────
APP_REQUESTS.inc()
update_metrics_for_scrape()
st.set_page_config(page_title="Dashboard Nilai Penjualan", layout="wide")
st.title("📈 Dashboard Klasifikasi Nilai Penjualan")
st.caption("Prediksi apakah suatu transaksi bernilai **NILAI TINGGI** atau **NILAI RENDAH**")

# -------------------------
# UX improvements: sidebar
# - user-adjustable threshold
# - quick model explanation for dashboard clarity
# -------------------------
default_threshold = st.session_state.get("threshold", 135.0)
threshold = st.sidebar.slider(
    "Ambang untuk NILAI TINGGI (USD)",
    min_value=0.0,
    max_value=5000.0,
    value=float(default_threshold),
    step=1.0,
    help="Atur ambang dalam USD yang digunakan untuk menandai prediksi sebagai Nilai Tinggi atau Rendah."
)
st.session_state["threshold"] = float(threshold)
st.sidebar.markdown("**Ringkasan model**")
st.sidebar.write("- Tipe: RandomForestRegressor")
st.sidebar.write("- Target: Total Amount (USD)")
st.sidebar.write("- Fitur utama: `Price per Unit`, `Quantity`")
st.sidebar.write("\nGunakan form utama untuk mencoba input dan lihat penjelasan singkat tentang prediksi di bawah.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 EDA (Eksplorasi Data)", "📈 Performa Model"])

# ─────────────────────────────────────────────
# TAB 1 — Prediksi
# ─────────────────────────────────────────────
with tab1:
    st.subheader("Input Data Penjualan")

    col1, col2 = st.columns(2)
    with col1:
        gender       = st.selectbox("Gender", ["Male", "Female"])
        age          = st.number_input("Age", min_value=18, max_value=100, value=30)
    with col2:
        tanggal      = st.date_input("Tanggal Transaksi", value=pd.to_datetime("2023-08-05"))
        product_cat  = st.selectbox("Product Category", ["Beauty", "Clothing", "Electronics", "Home", "Sports"])
    
    col3, col4 = st.columns(2)
    with col3:
        quantity     = st.number_input("Quantity", min_value=1, max_value=100, value=5)
    with col4:
        price_per_unit = st.number_input("Price per Unit", min_value=1, max_value=100000, value=500)

    if st.button("🔍 Prediksi Tingkat Nilai"):
        if model is None:
            st.error("Model belum tersedia. Jalankan pipeline training terlebih dahulu.")
        else:
            # Simple encoding for demo (same as LabelEncoder)
            gender_map = {"Male": 0, "Female": 1}
            product_map = {"Beauty": 0, "Clothing": 1, "Electronics": 2, "Home": 3, "Sports": 4}
            
            # Prepare input with all required features (in same order as training)
            # Convert Date to numeric (days since epoch)
            date_timestamp = pd.Timestamp(tanggal)
            date_numeric = (date_timestamp - pd.Timestamp("1970-01-01")).days
            
            input_data = pd.DataFrame([{
                "Transaction ID": 9999,  # Dummy numeric value
                "Date": float(date_numeric),  # Convert to numeric format
                "Customer ID": 9999.0,  # Dummy numeric value
                "Gender": float(gender_map.get(gender, 0)),
                "Age": float(age),
                "Product Category": float(product_map.get(product_cat, 0)),
                "Quantity": float(quantity),
                "Price per Unit": float(price_per_unit)
            }])

            # IMPORTANT: Scale only numeric columns using the scaler fitted from dataset
            if scaler is not None:
                num_cols = ["Age", "Quantity", "Price per Unit"]
                cols_to_scale = [c for c in num_cols if c in input_data.columns]
                input_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale])

            # Susun urutan kolom persis seperti training:
            input_data = input_data[['Transaction ID', 'Date', 'Customer ID', 'Gender', 'Age', 'Product Category', 'Quantity', 'Price per Unit']]

            try:
                start_time = time.time()
                prediction = model.predict(input_data)[0]
                latency = time.time() - start_time

                # Since model is a Regressor, use threshold (user adjustable) to classify HIGH/LOW Value
                THRESHOLD = float(st.session_state.get("threshold", 135.0))
                is_high_value = 1 if prediction >= THRESHOLD else 0
                # Very simple normalized confidence for display only
                confidence = min(max(prediction / (THRESHOLD * 2), 0.0), 1.0)

                # Update Prometheus metrics
                PREDICTION_TOTAL.inc()
                PREDICTION_LATENCY.observe(latency)
                LAST_LATENCY.set(latency)
                INFERENCE_TOTAL.inc()
                INFERENCE_LATENCY.observe(latency)
                MODEL_CONFIDENCE_HIGH.set(confidence if is_high_value == 1 else (1.0 - confidence))
                MODEL_CONFIDENCE_LOW.set((1.0 - confidence) if is_high_value == 1 else confidence)
                if is_high_value == 1:
                    HIGH_VALUE_TOTAL.inc()
                else:
                    LOW_VALUE_TOTAL.inc()

                # Perbarui metrik runtime agar Prometheus yang melakukan scrape melihat nilai terbaru
                update_metrics_for_scrape()

                # Display result with clearer context and baseline comparison
                if is_high_value == 1:
                    st.success(f"🟢 **NILAI TINGGI** — Prediksi nilai penjualan: **${prediction:,.2f}** (di atas ambang ${THRESHOLD:,.2f})")
                else:
                    st.warning(f"🔴 **NILAI RENDAH** — Prediksi nilai penjualan: **${prediction:,.2f}** (di bawah ambang ${THRESHOLD:,.2f})")

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Nilai Prediksi (USD)", f"${prediction:,.2f}")
                col_b.metric("Klasifikasi", "NILAI TINGGI 🟢" if is_high_value == 1 else "NILAI RENDAH 🔴")
                col_c.metric("Latensi", f"{latency*1000:.1f} ms")

                # Simple baseline and explanation: baseline = Quantity * Price per Unit
                baseline = float(quantity) * float(price_per_unit)
                delta = prediction - baseline

                with st.expander("🔎 Penjelasan singkat tentang prediksi (klik untuk detail)"):
                    st.write("**Garis dasar (Jumlah × Harga per Unit)**: ${:,.2f}".format(baseline))
                    st.write("**Prediksi model**: ${:,.2f}".format(prediction))
                    st.write("**Delta (prediksi − garis dasar)**: ${:,.2f}".format(delta))
                    st.markdown("Model ini adalah regressor — prediksi adalah **nilai penjualan (USD)**. Dashboard menggunakan ambang untuk menandai Nilai Tinggi/Rendah.")

                    # Tampilkan kepentingan fitur teratas sebagai wawasan cepat
                    try:
                        feature_names = [
                            "Transaction ID", "Date", "Customer ID", "Gender", "Age",
                            "Product Category", "Quantity", "Price per Unit"
                        ]
                        importances = pd.Series(model.feature_importances_, index=feature_names)
                        top = importances.sort_values(ascending=False).head(3)
                        st.write("**Fitur teratas yang mempengaruhi prediksi:**")
                        for fname, val in top.items():
                            st.write(f"- {fname}: {val:.2%}")
                    except Exception:
                        st.write("(Kepentingan fitur tidak tersedia)")
            except Exception as e:
                st.error(f"Error saat prediksi: {str(e)}")

# ─────────────────────────────────────────────
# TAB 2 — EDA Dataset
# ─────────────────────────────────────────────
with tab2:
    DATA_PATH = os.path.join(os.path.dirname(__file__),
                             "..", "data", "retail_sales_dataset.csv")
    if os.path.exists(DATA_PATH):
        import matplotlib.pyplot as plt
        import seaborn as sns

        df_raw = pd.read_csv(DATA_PATH)
        st.subheader("Preview Dataset Penjualan")
        st.dataframe(df_raw.head(20), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Baris",    df_raw.shape[0])
            st.metric("Total Kolom", df_raw.shape[1])

        st.subheader("Distribusi Total Amount (Nilai Penjualan)")
        fig, ax = plt.subplots(figsize=(8, 4))
        df_raw["Total Amount"].dropna().hist(bins=40, ax=ax, color="#3B82F6", edgecolor="white")
        ax.axvline(df_raw["Total Amount"].median(), color="navy", linestyle="--",
                   label=f"Median = {df_raw['Total Amount'].median():.1f}")
        ax.set_xlabel("Total Amount (USD)")
        ax.set_ylabel("Frekuensi")
        ax.legend()
        st.pyplot(fig)

        st.subheader("Rata-rata Total per Kategori Produk")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        df_raw.groupby("Product Category")["Total Amount"].mean().sort_values().plot(
            kind="barh", ax=ax2, color="#10B981")
        ax2.set_xlabel("Rata-rata Total (USD)")
        st.pyplot(fig2)

    else:
        st.warning("Dataset retail_sales_dataset.csv tidak ditemukan di folder data/. Copy file terlebih dahulu.")

# ─────────────────────────────────────────────
# TAB 3 — Model Performance
# ─────────────────────────────────────────────
with tab3:
    st.subheader("Info Model")
    if model is not None:
        st.success("✅ Model berhasil dimuat")
        st.json({
            "type":         type(model).__name__,
            "n_estimators": model.n_estimators,
            "max_depth":    str(model.max_depth),
            "n_features":   model.n_features_in_,
        })
        st.subheader("Kepentingan Fitur")
        feature_names = [
            "Transaction ID", "Date", "Customer ID", "Gender", "Age", 
            "Product Category", "Quantity", "Price per Unit"
        ]
        importances = pd.Series(model.feature_importances_, index=feature_names)
        fig4, ax4 = plt.subplots(figsize=(7, 4))
        importances.sort_values().plot(kind="barh", ax=ax4, color="#10B981")
        ax4.set_xlabel("Importance")
        st.pyplot(fig4)
    else:
        st.error("Model belum tersedia. Jalankan training pipeline terlebih dahulu.")

    st.subheader("Endpoint Metrik Prometheus")
    st.info("Prometheus akan melakukan *scrape* langsung ke endpoint metrics aplikasi (port 8000). Pastikan Prometheus dikonfigurasi untuk scrape `http://<host>:8000/metrics`.")
    st.info("""
    ✅ GC metrics (`python_gc_objects_collected_total`, `python_gc_collections_total`) dan metrik inference
    tersedia lewat endpoint `/metrics` di port 8000. Aplikasi ini memperbarui nilai GC setiap kali prediksi dilakukan
    sehingga Prometheus akan menangkap snapshot terbaru saat melakukan scrape.
    """)

    st.subheader("📋 Daftar Query Prometheus (PromQL)")
    st.code("""
# ── GC (Garbage Collector) Metrics ────────────────────────
# Total objek Python yang berhasil di-GC (per generasi)
python_gc_objects_collected_total

# Total objek yang TIDAK BISA di-GC (memory leak indicator)
python_gc_objects_uncollectable_total

# Jumlah GC collection yang terjadi per generasi
python_gc_collections_total

# ── Inference Metrics ─────────────────────────────────────
# Total prediksi yang sudah dibuat
prediction_total

# Total inference API calls
inference_requests_total

# Latency prediksi (histogram — rata-rata)
rate(inference_latency_seconds_sum[5m]) / rate(inference_latency_seconds_count[5m])

# Latency prediksi terakhir (gauge)
prediction_last_latency_seconds

# Persentil 95 latency (5 menit terakhir)
histogram_quantile(0.95, rate(prediction_latency_seconds_bucket[5m]))

# ── Target / Prediction Distribution ──────────────────────
# Total prediksi High Value
prediction_high_value_total

# Total prediksi Low Value
prediction_low_value_total

# Confidence terakhir untuk High Value
model_confidence_high_value

# Confidence terakhir untuk Low Value
model_confidence_low_value

# ── Model & App Metrics ───────────────────────────────────
# Akurasi model yang sedang aktif
model_accuracy

# Total request ke dashboard Streamlit
app_requests_total

# ── Process Metrics (otomatis dari Python) ─────────────────
# Memory RSS yang digunakan proses (bytes)
process_resident_memory_bytes

# CPU seconds yang digunakan
process_cpu_seconds_total
    """, language="promql")

    st.subheader("🎯 Cara Membuka Prometheus GUI")
    st.markdown("""
    1. Jalankan `prometheus.exe --config.file=prometheus.yml` di folder Prometheus lokal
    2. Buka browser → **`http://localhost:9090`**
    3. Di kolom **Expression**, ketik salah satu query di atas lalu klik **Execute**
    4. Pilih tab **Graph** untuk melihat grafik waktu, atau **Table** untuk nilai sekarang
    5. Buka **`http://localhost:9090/targets`** untuk melihat status scrape endpoint
    """)