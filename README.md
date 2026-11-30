# Telco Insight Studio — Customer Churn Streamlit

Aplikasi Streamlit dengan antarmuka baru bernama Telco Insight Studio. Desain menggunakan palet teal, latar terang, tipografi modern, dan navigasi gelap; bukan salinan tampilan situs referensi. Aplikasi menggabungkan prediksi pelanggan, hasil EDA dan eksperimen notebook Pekan 1–5, evaluasi model, serta penjelasan materi presentasi.

## Menjalankan aplikasi (Windows 11)

1. Ekstrak ZIP.
2. Buka folder `Customer-Churn-Streamlit` di VS Code.
3. Buka Terminal.
4. Buat virtual environment:

   ```bash
   py -m venv .venv
   ```

5. Aktifkan:

   ```bash
   .venv\Scripts\activate
   ```

6. Pasang library:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

7. Jalankan:

   ```bash
   streamlit run app.py
   ```

## Navigasi aplikasi

- Ringkasan
- Prediksi Pelanggan
- Dataset & EDA
- Alur & Preprocessing
- Perbandingan Model (5-fold CV)
- Eksperimen PCA
- Evaluasi Akhir
- Materi Presentasi
- Tentang Notebook

## Struktur folder

```text
Customer-Churn-Streamlit/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── telco_customer_churn.csv
├── models/
│   └── model_telco_churn.joblib
└── referensi/
    ├── ML_Pekan_1-5_Rapi.ipynb
    └── Presentasi_Customer_Churn.pptx
```

## Catatan metodologi

- Model aplikasi adalah pipeline Logistic Regression dengan imputasi, scaling fitur numerik, OneHotEncoder, dan class_weight balanced.
- Split data: 80:20, stratified, random_state=42.
- Hasil akhir pada data testing sesuai notebook: Accuracy 73.81%, Precision 50.43%, Recall 78.34%, F1-Score 61.36%, ROC-AUC 84.16%.
- Hasil cross-validation dan eksperimen PCA ditampilkan berdasarkan output notebook.
- Prediksi merupakan alat bantu analisis, bukan kepastian pelanggan akan churn.
