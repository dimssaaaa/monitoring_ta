# MLOps Pipeline: Sales Value Classification

## Deskripsi Proyek

Repositori ini merupakan implementasi arsitektur Machine Learning Operations (MLOps) end-to-end untuk mendeteksi dan mengklasifikasikan transaksi penjualan menjadi kategori `High_Value` atau `Low_Value`. 

## Struktur Direktori

```
.
├── data/                           # Direktori penyimpanan raw data
├── membangun_model/                # Skrip pengembangan awal dan proses tuning model
├── Monitoring_dan_Logging/         # Source code Streamlit app dan Prometheus metrics
│   └── app.py                      # Dashboard Streamlit
├── notebooks/                      # Notebook untuk preprocessing dan EDA
├── preprocessing/                  # Source code pemrosesan ulang (khusus CI/CD)
├── Workflow-CI/                    # Skrip pelatihan model otomatis
│   ├── MLProject                   # Konfigurasi MLflow project
│   ├── modelling.py                # Training script
│   ├── conda.yaml                  # Conda environment specification
│   └── outputs/
│       └── rf_model.pkl            # Model terlatih
├── .github/workflows/              # Konfigurasi GitHub Actions
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore patterns
└── README.md                       # Dokumentasi proyek
```

## Instalasi

### Prerequisites
- Python 3.8 atau lebih baru
- Git

### Langkah-Langkah

1. Clone repository:
```bash
git clone <repository-url>
cd MLOps-Experiment
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Jalankan aplikasi Streamlit:
```bash
cd Monitoring_dan_Logging
streamlit run app.py
```

## Fitur Utama

- **Data Preprocessing**: Pembersihan dan analisis data
- **Model Development**: Pengembangan dan tuning model machine learning
- **Model Tracking**: Integrasi dengan MLflow untuk tracking experiments
- **Continuous Integration**: Automated training dengan GitHub Actions
- **Monitoring & Observability**: Prometheus untuk monitoring metrics
- **Model Serving**: Streamlit untuk interface prediksi

## Lisensi

MIT License
