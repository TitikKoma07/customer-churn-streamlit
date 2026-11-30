import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------
# KONFIGURASI DAN PEMUATAN ASET
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model_telco_churn.joblib"
DATA_PATH = BASE_DIR / "data" / "telco_customer_churn.csv"

st.set_page_config(
    page_title="Telco Churn Analytics",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    return data

if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Aset model atau dataset tidak ditemukan. Pastikan folder models/ dan data/ ikut disertakan.")
    st.stop()

try:
    model = load_model()
    df = load_data()
except Exception as exc:
    st.error(f"Gagal memuat aset aplikasi: {exc}")
    st.stop()

# ---------------------------------------------------------
# TEMA DAN DATA HASIL NOTEBOOK
# ---------------------------------------------------------
st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
  --bg: #0b1924;
  --surface: #132936;
  --surface2: #193744;
  --ink: #edf7f7;
  --muted: #a8bec5;
  --teal: #32c6bd;
  --coral: #f08b73;
  --line: #294653;
}

.stApp {
  background:
    radial-gradient(circle at 85% 0%, rgba(50,198,189,.10), transparent 28rem),
    #0b1924;
  color: var(--ink);
  font-family: 'DM Sans', sans-serif;
}

.block-container {
  width: 100%;
  max-width: 1420px;
  box-sizing: border-box;
  padding: 2rem clamp(1rem, 3vw, 2.5rem) 3rem;
}

h1, h2, h3, h4,
[data-testid="stMarkdownContainer"] {
  color: var(--ink);
}

h1, h2, h3, h4 {
  font-family: 'Manrope', sans-serif;
}

p, li, label,
.stCaption,
[data-testid="stWidgetLabel"] {
  color: var(--muted);
}


/* SIDEBAR: RESPONSIVE */
[data-testid="stSidebar"] {
  width: 280px !important;
  min-width: 280px !important;
  background:
    radial-gradient(circle at 5% 5%, rgba(50,198,189,.18), transparent 16rem),
    linear-gradient(165deg, #102b3a, #123545 58%, #0d2937);
  border-right: 1px solid rgba(255,255,255,.08);
}


[data-testid="stSidebar"] * {
  color: #e8f1f2;
}

/* KARTU METRIK */
div[data-testid="stMetric"] {
  background: #132936;
  border: 1px solid #294653;
  padding: 18px;
  border-radius: 17px;
  box-shadow: 0 8px 24px rgba(0,0,0,.15);
  transition: .2s ease;
}

div[data-testid="stMetric"]:hover {
  transform: translateY(-4px);
  border-color: #32c6bd;
}

div[data-testid="stMetric"] label {
  color: #a8bec5;
}

div[data-testid="stMetric"] [data-testid="stMetricValue"] {
  color: #edf7f7;
  font-family: 'Manrope', sans-serif;
}

/* FORM DAN EXPANDER */
div[data-testid="stForm"],
div[data-testid="stExpander"] {
  background: #132936;
  border: 1px solid #294653;
  border-radius: 16px;
}

div[data-testid="stForm"] {
  padding: 1.3rem;
}

/* INPUT */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div {
  background: #193744;
  border-color: #365665;
  border-radius: 10px;
}

input, textarea {
  color: #edf7f7 !important;
}

/* TOMBOL */
.stButton button,
.stFormSubmitButton button {
  background: linear-gradient(110deg, #087f8c, #19a99f);
  color: white;
  border: 0;
  border-radius: 11px;
  font-weight: 700;
  min-height: 2.8rem;
  transition: .2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
  background: #20b7ac;
  color: white;
  transform: translateY(-2px);
}

/* HEADER */
.hero {
  position: relative;
  overflow: hidden;
  padding: 2rem 2.2rem;
  border-radius: 22px;
  background: linear-gradient(112deg, #123747, #087f8c);
  border: 1px solid rgba(255,255,255,.12);
  margin: .25rem 0 1.6rem;
  box-shadow: 0 16px 35px rgba(0,0,0,.2);
}


.hero h1 {
  color: #ffffff;
  font-size: clamp(1.5rem, 3vw, 2.25rem);
  line-height: 1.3;
  max-width: 100%;
  white-space: normal;
  overflow-wrap: break-word;
  margin-bottom: 0.8rem;
}

.hero p {
  color: #d5eeee;
  font-size: clamp(0.85rem, 1.2vw, 1rem);
  line-height: 1.6;
  max-width: 100%;
  white-space: normal;
  overflow-wrap: break-word;
}

.hero p {
  color: #d5eeee;
}

/* TABEL DAN GARIS */
[data-testid="stDataFrame"] {
  border: 1px solid #294653;
  border-radius: 12px;
  overflow: hidden;
}

hr {
  border-color: #294653;
}

.small-note {
  color: #a8bec5;
  font-size: .9rem;
}


/* =====================================
   PERBAIKAN TAMPILAN PREDIKSI PELANGGAN
===================================== */

/* Judul kelompok input */
[data-testid="stForm"] [data-testid="stMarkdownContainer"] h4 {
    color: #32c6bd !important;
    font-size: 17px;
    font-weight: 800;
    border-bottom: 1px solid #294653;
    padding-bottom: 10px;
    margin-top: 15px;
}

/* Label setiap input */
[data-testid="stForm"] [data-testid="stWidgetLabel"] p {
    color: #edf7f7 !important;
    font-weight: 600;
}

/* Tulisan di dalam kotak input */
[data-testid="stForm"] input {
    color: #ffffff !important;
}

/* Background kotak pilihan */
[data-testid="stForm"] [data-baseweb="select"] > div {
    background-color: #193744 !important;
    border-color: #365665 !important;
}

/* Tulisan pilihan */
[data-testid="stForm"] [data-baseweb="select"] span {
    color: #ffffff !important;
}

/* Tombol prediksi */
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(110deg, #087f8c, #19a99f);
    color: #ffffff !important;
    border-radius: 11px;
    font-weight: 700;
}

/* Judul hasil prediksi */
[data-testid="stMarkdownContainer"] h3 {
    color: #32c6bd !important;
}

/* Keterangan hasil */
[data-testid="stAlert"] p {
    color: #ffffff !important;
}


/* RESPONSIVE DESIGN */
@media (max-width: 900px) {

  .block-container {
    padding-left: 1rem;
    padding-right: 1rem;
  }

  .hero {
    padding: 1.5rem;
  }

  .hero h1 {
    font-size: 1.8rem;
    line-height: 1.3;
  }

  .hero p {
    font-size: 0.95rem;
  }

  div[data-testid="stMetric"] {
    padding: 12px;
  }

}

@media (max-width: 600px) {

  .hero {
    padding: 1.2rem;
    border-radius: 16px;
  }

  .hero h1 {
    font-size: 1.5rem;
  }

  .hero p {
    font-size: 0.9rem;
  }

  h1 {
    font-size: 1.6rem;
  }

  h2 {
    font-size: 1.35rem;
  }

  h3 {
    font-size: 1.15rem;
  }

  div[data-testid="stMetric"] {
    padding: 10px;
  }

}

</style>
""", unsafe_allow_html=True)

cv_results = pd.DataFrame([
    ["Logistic Regression",74.85,51.69,80.13,62.83,84.60],
    ["K-Nearest Neighbors",76.50,56.00,53.51,54.70,78.25],
    ["Decision Tree",74.21,50.97,77.73,61.52,82.76],
], columns=["Model","Accuracy","Precision","Recall","F1-Score","ROC-AUC"])

pca_results = pd.DataFrame([
    ["Logistic Regression","Tanpa PCA",74.85,51.69,80.13,62.83,84.60],
    ["Logistic Regression","Dengan PCA",74.80,51.64,79.40,62.56,84.43],
    ["KNN","Tanpa PCA",76.50,56.00,53.51,54.70,78.25],
    ["KNN","Dengan PCA",76.48,55.97,53.58,54.72,78.29],
    ["Decision Tree","Tanpa PCA",74.21,50.97,77.73,61.52,82.76],
    ["Decision Tree","Dengan PCA",73.02,49.67,78.73,60.78,82.26],
], columns=["Algoritma","Metode","Accuracy","Precision","Recall","F1-Score","ROC-AUC"])

final_metrics = {
    "Accuracy": 73.81, "Precision": 50.43, "Recall": 78.34,
    "F1-Score": 61.36, "ROC-AUC": 84.16
}
cm = np.array([[747,288],[81,293]])

# ---------------------------------------------------------
# FUNGSI TEMA GRAFIK
# ---------------------------------------------------------

def style_chart(fig, title=None):
    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=title,
            font=dict(size=18, color="#edf7f7")
        ) if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#d9e9ec",
            size=12
        ),
        margin=dict(l=25, r=25, t=65, b=35),
        hoverlabel=dict(
            bgcolor="#193744",
            font_color="#ffffff"
        )
    )

    fig.update_xaxes(
        showgrid=False,
        zeroline=False
    )

    fig.update_yaxes(
        gridcolor="rgba(168,190,197,.12)",
        zeroline=False
    )

    return fig
# ---------------------------------------------------------
# SIDEBAR NAVIGASI
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-symbol">
        <svg viewBox="0 0 64 64" role="img" aria-label="Telco Insight Studio logo">
          <defs>
            <linearGradient id="telcoGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stop-color="#39c6c0"/>
              <stop offset="100%" stop-color="#e87961"/>
            </linearGradient>
          </defs>
          <circle cx="32" cy="32" r="27" fill="none" stroke="url(#telcoGrad)" stroke-width="3.5"/>
          <circle cx="32" cy="32" r="17" fill="none" stroke="#bce8e5" stroke-opacity=".8" stroke-width="2"/>
          <path d="M12 34h10l5-10 8 19 6-12h11" fill="none" stroke="url(#telcoGrad)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
          <circle cx="32" cy="32" r="3.5" fill="#fff"/>
        </svg>
      </div>
      <div class="brand-name">Telco Insight<br>Studio</div>
      <div class="brand-sub">CUSTOMER INTELLIGENCE · ML</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("WORKSPACE  /  NAVIGATION")
    st.divider()
    page_options = {
        "◈  Ringkasan": "Ringkasan",
        "✦  Prediksi Pelanggan": "Prediksi Pelanggan",
        "▦  Dataset & EDA": "Dataset & EDA",
        "⌁  Alur & Preprocessing": "Alur & Preprocessing",
        "⇄  Perbandingan Model": "Perbandingan Model",
        "◎  Eksperimen PCA": "Eksperimen PCA",
        "▤  Evaluasi Akhir": "Evaluasi Akhir",
        "▧  Materi Presentasi": "Materi Presentasi",
        "ⓘ  Tentang Notebook": "Tentang Notebook",
    }
    selected_page = st.selectbox(
        "JELAJAHI WORKSPACE",
        list(page_options.keys()),
        index=0,
        label_visibility="visible"
    )
    page = page_options[selected_page]
    st.divider()
    st.markdown("""
    <div class="sidebar-foot">
      <div class="status-title"><span class="status-dot"></span>Prediction engine ready</div>
      <div class="status-copy">Model dan dataset berhasil dimuat</div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("Based on project notebook & presentation")

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>Customer intelligence, made actionable.</h1>
  <p>Dashboard analitik untuk memahami pola pelanggan, mengevaluasi model, dan memperkirakan risiko berhenti berlangganan.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# HALAMAN 1: RINGKASAN
# ---------------------------------------------------------
if page == "Ringkasan":
    st.subheader("Gambaran umum")
    a,b,c,d = st.columns(4)
    a.metric("Jumlah pelanggan", f"{len(df):,}")
    b.metric("Jumlah kolom", str(df.shape[1]))
    c.metric("Fitur model", "19")
    d.metric("Algoritma utama", "Logistic Regression")
    st.divider()
    left,right = st.columns([1.15,1])
    with left:
        st.markdown("### Tujuan aplikasi")
        st.write("Mengenali pelanggan yang berpotensi berhenti menggunakan layanan telekomunikasi agar perusahaan dapat menyusun strategi retensi pelanggan.")
        st.markdown("### Isi aplikasi")
        st.write("- Prediksi pelanggan melalui form input manual.")
        st.write("- Eksplorasi dataset dan distribusi churn.")
        st.write("- Penjelasan preprocessing dan alur machine learning.")
        st.write("- Perbandingan tiga algoritma dan eksperimen PCA.")
        st.write("- Evaluasi akhir Logistic Regression.")
    with right:
        target_counts = df["Churn"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
        fig = px.pie(target_counts, names="Status", values="Jumlah", hole=.55,
                     title="Distribusi Target Churn", color="Status",
                     color_discrete_map={"No":"#38bdf8","Yes":"#fb923c"})
        fig.update_layout(template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.info("Gunakan menu di sisi kiri untuk melihat hasil notebook dan penjelasan materi presentasi secara lebih lengkap.")

# ---------------------------------------------------------
# HALAMAN 2: PREDIKSI
# ---------------------------------------------------------
elif page == "Prediksi Pelanggan":
    st.subheader("Customer risk assessment")
    st.write("Isi karakteristik pelanggan berikut. Model akan menghasilkan kelas prediksi dan probabilitas churn.")
    with st.form("customer_prediction_form"):
        st.markdown("#### 1. Profil pelanggan")
        c1,c2,c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender",["Female","Male"])
            senior = st.selectbox("Senior Citizen",[0,1],format_func=lambda x:"Yes" if x else "No")
        with c2:
            partner = st.selectbox("Partner",["Yes","No"])
            dependents = st.selectbox("Dependents",["Yes","No"])
        with c3:
            tenure = st.number_input("Tenure (bulan)",0,72,12)
            phone = st.selectbox("Phone Service",["Yes","No"])
        st.markdown("#### 2. Layanan")
        c1,c2,c3 = st.columns(3)
        with c1:
            internet = st.selectbox("Internet Service",["DSL","Fiber optic","No"])
            multiple = st.selectbox("Multiple Lines",["No phone service"] if phone=="No" else ["No","Yes"])
        with c2:
            internet_options = ["No internet service"] if internet=="No" else ["No","Yes"]
            online_security = st.selectbox("Online Security",internet_options)
            online_backup = st.selectbox("Online Backup",internet_options)
        with c3:
            device_protection = st.selectbox("Device Protection",internet_options)
            tech_support = st.selectbox("Tech Support",internet_options)
        c1,c2 = st.columns(2)
        with c1:
            streaming_tv = st.selectbox("Streaming TV",internet_options)
        with c2:
            streaming_movies = st.selectbox("Streaming Movies",internet_options)
        st.markdown("#### 3. Kontrak dan pembayaran")
        c1,c2,c3 = st.columns(3)
        with c1:
            contract = st.selectbox("Contract",["Month-to-month","One year","Two year"])
        with c2:
            paperless = st.selectbox("Paperless Billing",["Yes","No"])
        with c3:
            payment = st.selectbox("Payment Method",[
                "Electronic check","Mailed check",
                "Bank transfer (automatic)","Credit card (automatic)"
            ])
        st.markdown("#### 4. Biaya")
        c1,c2 = st.columns(2)
        with c1:
            monthly = st.number_input("Monthly Charges ($)",min_value=0.0,value=70.0,step=1.0)
        with c2:
            total = st.number_input("Total Charges ($)",min_value=0.0,value=840.0,step=1.0)
        submitted = st.form_submit_button("🔍 PREDIKSI CUSTOMER CHURN",use_container_width=True)
    if submitted:
        input_data = pd.DataFrame([{
            "gender":gender,"SeniorCitizen":senior,"Partner":partner,"Dependents":dependents,
            "tenure":tenure,"PhoneService":phone,"MultipleLines":multiple,
            "InternetService":internet,"OnlineSecurity":online_security,"OnlineBackup":online_backup,
            "DeviceProtection":device_protection,"TechSupport":tech_support,
            "StreamingTV":streaming_tv,"StreamingMovies":streaming_movies,"Contract":contract,
            "PaperlessBilling":paperless,"PaymentMethod":payment,
            "MonthlyCharges":monthly,"TotalCharges":total
        }], columns=model.feature_names_in_)
        try:
            pred = int(model.predict(input_data)[0])
            probability = float(model.predict_proba(input_data)[0][list(model.classes_).index(1)])*100
            st.divider()
            st.markdown("### Hasil Prediksi")
            r1,r2 = st.columns([1,1])
            with r1:
                if pred == 1:
                    st.error("⚠️ BERpotensi CHURN".upper())
                    st.write("Model memperkirakan pelanggan berisiko berhenti menggunakan layanan.")
                else:
                    st.success("✅ TIDAK BERPOTENSI CHURN")
                    st.write("Model memperkirakan pelanggan tidak berhenti menggunakan layanan.")
            with r2:
                st.metric("Probabilitas churn",f"{probability:.2f}%")
                st.progress(min(max(probability/100,0),1))
                st.caption("Probabilitas merupakan estimasi model, bukan kepastian perilaku pelanggan.")
            if probability >= 50:
                st.warning("Saran: pelanggan dapat diprioritaskan untuk ditinjau melalui program retensi.")
            else:
                st.info("Saran: tetap pantau pengalaman dan kepuasan pelanggan.")
            with st.expander("Lihat data yang dikirim ke model"):
                st.dataframe(input_data,use_container_width=True)
        except Exception as exc:
            st.error(f"Prediksi gagal: {exc}")

# ---------------------------------------------------------
# HALAMAN 3: DATASET DAN EDA
# ---------------------------------------------------------
elif page == "Dataset & EDA":
    st.subheader("Eksplorasi data pelanggan")
    st.write("Notebook menggunakan dataset pelanggan telekomunikasi dengan 7.043 baris dan 21 kolom. Target klasifikasi adalah `Churn` (Yes/No).")
    a,b,c = st.columns(3)
    a.metric("Baris",f"{df.shape[0]:,}")
    b.metric("Kolom",str(df.shape[1]))
    c.metric("Fitur untuk model","19")
    st.markdown("#### Contoh data")
    st.dataframe(df.head(12),use_container_width=True)
    st.markdown("#### Distribusi target")
    counts = df["Churn"].value_counts().rename_axis("Churn").reset_index(name="Jumlah")
    l,r = st.columns(2)
    with l:
        fig = px.bar(counts,x="Churn",y="Jumlah",color="Churn",
                     color_discrete_map={"No":"#38bdf8","Yes":"#fb923c"},text="Jumlah",
                     title="Jumlah pelanggan berdasarkan status")
        fig.update_layout(template="plotly_white",showlegend=False)
        st.plotly_chart(fig,use_container_width=True)
    with r:
        proportions = df["Churn"].value_counts(normalize=True).mul(100).rename_axis("Churn").reset_index(name="Persentase")
        fig = px.pie(proportions,names="Churn",values="Persentase",hole=.45,
                     title="Proporsi churn",color="Churn",
                     color_discrete_map={"No":"#38bdf8","Yes":"#fb923c"})
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Ringkasan EDA dari notebook")
    eda1,eda2,eda3 = st.columns(3)
    eda1.metric("Tidak churn","5.174","73,46%")
    eda2.metric("Churn","1.869","26,54%")
    eda3.metric("Imbalance ratio","2,77 : 1")
    st.write("Notebook memeriksa 10 masalah kritis EDA. Ringkasan hasil pemeriksaannya:")
    eda_checks = pd.DataFrame([
        ["M1 — Data leakage","Split 5.634 data training dan 1.409 data testing; preprocessing model dipelajari di pipeline."],
        ["M2 — Missing value","11 nilai TotalCharges kosong setelah konversi numerik pada pemeriksaan awal; tahap berikutnya menangani/mengimputasi nilai tersebut."],
        ["M3 — Masking effect outlier","Pekan 4 menemukan 136 kandidat outlier TotalCharges dengan Modified Z-Score; fitur numerik lain 0."],
        ["M4 — Valid outlier / true signal","Pemeriksaan IQR pada tahap Pekan 4 tidak menemukan outlier pada tenure, MonthlyCharges, dan TotalCharges."],
        ["M5 — Multikolinearitas","Korelasi tenure–TotalCharges = 0,826; VIF TotalCharges = 9,511."],
        ["M6 — Pearson vs Spearman","Notebook membandingkan korelasi Pearson dan Spearman serta Mutual Information."],
        ["M7 — Multimodalitas","Distribusi diperiksa secara visual untuk melihat kemungkinan lebih dari satu puncak."],
        ["M8 — Skewed data & scaling","Skewness TotalCharges = 0,963 (moderately skewed); transformasi log1p dieksplorasi."],
        ["M9 — Class imbalance","Churn No = 73,46%; Churn Yes = 26,54%; rasio 2,77 : 1."],
        ["M10 — ID unik","CustomerID memiliki rasio unik 100% dan dikeluarkan dari fitur model."]
    ],columns=["Pemeriksaan","Hasil dari notebook"])
    st.dataframe(eda_checks,use_container_width=True,hide_index=True)
    st.caption("Catatan: beberapa pemeriksaan muncul pada tahap notebook yang berbeda. Angka missing value 11 berasal dari konversi awal TotalCharges; tahap persiapan berikutnya menangani nilai tersebut.")
    with st.expander("Hasil pemeriksaan numerik yang tercatat di notebook"):
        st.dataframe(pd.DataFrame({
            "Fitur":["tenure","MonthlyCharges","TotalCharges"],
            "VIF":[5.837,3.217,9.511],
            "Pearson":[-0.352,0.193,-0.198],
            "Spearman":[-0.367,0.185,-0.230],
            "Mutual Information":[0.067,0.040,0.045],
            "Outlier Modified Z-Score":[0,0,136]
        }),use_container_width=True)
        st.caption("Angka di atas disalin dari output EDA notebook. Modified Z-Score mendeteksi 136 outlier pada TotalCharges.")

# ---------------------------------------------------------
# HALAMAN 4: ALUR DAN PREPROCESSING
# ---------------------------------------------------------
elif page == "Alur & Preprocessing":
    st.subheader("Alur Pengolahan Data")
    stages = [
        ("1. Data mentah","Dataset Telco Customer Churn berisi informasi demografi, layanan, kontrak, pembayaran, dan status churn."),
        ("2. Pembersihan","TotalCharges dikonversi menjadi numerik. Nilai yang tidak dapat dikonversi diperlakukan sebagai missing value lalu diisi 0 pada persiapan data Pekan 5."),
        ("3. Encoding","Fitur kategorikal diubah menjadi angka dengan OneHotEncoder agar dapat diproses algoritma."),
        ("4. Split data","Data dibagi 80% training (5.634 baris) dan 20% testing (1.409 baris) menggunakan stratify agar proporsi target terjaga."),
        ("5. Training","Tiga model yang dibuat: Logistic Regression, K-Nearest Neighbors, dan Decision Tree."),
        ("6. Evaluasi","Kinerja dibandingkan memakai Accuracy, Precision, Recall, F1-Score, dan ROC-AUC."),
        ("7. Aplikasi","Model Logistic Regression disimpan bersama preprocessing dan digunakan untuk prediksi pelanggan melalui Streamlit.")
    ]
    for title,desc in stages:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.write(desc)
    st.markdown("#### Penjelasan preprocessing")
    with st.expander("Missing values"):
        st.write("Notebook memeriksa nilai kosong dan mengubah TotalCharges ke numerik. Pada pipeline, fitur numerik diimputasi menggunakan median, sedangkan fitur kategorikal menggunakan modus (most frequent).")
    with st.expander("Encoding"):
        st.write("OneHotEncoder mengubah kategori seperti Contract dan PaymentMethod menjadi kolom indikator numerik. `handle_unknown='ignore'` mencegah error saat aplikasi menerima kategori yang tidak dikenal saat training.")
    with st.expander("Scaling"):
        st.write("StandardScaler menstandarkan fitur numerik. Langkah ini penting terutama untuk KNN karena KNN menghitung jarak antar data.")
    with st.expander("Train-test split dan cross-validation"):
        st.write("Train-test split stratified 80:20 menyisihkan data uji untuk evaluasi akhir. 5-Fold Stratified Cross-Validation dilakukan pada data training untuk membandingkan kestabilan model.")

# ---------------------------------------------------------
# HALAMAN 5: PERBANDINGAN MODEL
# ---------------------------------------------------------
elif page == "Perbandingan Model":
    st.subheader("Perbandingan 3 Algoritma")
    st.write("Tabel berikut merupakan hasil 5-Fold Stratified Cross-Validation dari notebook Pekan 5. Nilai disajikan dalam persen.")
    st.dataframe(cv_results.style.format({c:"{:.2f}%" for c in cv_results.columns if c!="Model"}),use_container_width=True,hide_index=True)
    metric_choice = st.selectbox("Pilih metrik untuk grafik",["Accuracy","Precision","Recall","F1-Score","ROC-AUC"])
    fig = px.bar(cv_results,x="Model",y=metric_choice,color="Model",text_auto=".2f",
                 title=f"Perbandingan {metric_choice} (5-Fold CV)")
    fig.update_layout(template="plotly_white",showlegend=False,yaxis_title="Persentase (%)")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Interpretasi")
    st.write("- Logistic Regression memperoleh Recall 80,13% dan ROC-AUC 84,60%, tertinggi pada dua metrik tersebut.")
    st.write("- KNN memperoleh Accuracy 76,50% dan Precision 56,00%, tetapi Recall-nya 53,51%.")
    st.write("- Decision Tree memperoleh Recall 77,73%, dengan ROC-AUC 82,76%.")
    st.info("Logistic Regression dipilih sebagai kandidat model utama berdasarkan Recall dan ROC-AUC yang tinggi, bukan karena memiliki Accuracy tertinggi.")

# ---------------------------------------------------------
# HALAMAN 6: PCA
# ---------------------------------------------------------
elif page == "Eksperimen PCA":
    st.subheader("Eksperimen Perbandingan Model dengan dan tanpa PCA")
    st.write("Notebook menguji PCA pada fitur numerik. PCA mempertahankan komponen berdasarkan target cumulative explained variance minimal 90%; fitur kategorikal tetap melalui encoding.")
    st.dataframe(pca_results.style.format({c:"{:.2f}%" for c in ["Accuracy","Precision","Recall","F1-Score","ROC-AUC"]}),use_container_width=True,hide_index=True)
    variance = pd.DataFrame({"Komponen":["PC1","PC2","PC3"],"Explained Variance":[72.69,25.33,1.99]})
    variance["Kumulatif"] = variance["Explained Variance"].cumsum()
    l,r = st.columns(2)
    with l:
        fig=px.bar(variance,x="Komponen",y="Explained Variance",text_auto=".2f",title="Explained variance PCA")
        fig.update_layout(template="plotly_white",yaxis_title="Variansi (%)")
        st.plotly_chart(fig,use_container_width=True)
    with r:
        fig=px.line(variance,x="Komponen",y="Kumulatif",markers=True,text="Kumulatif",title="Variansi kumulatif")
        fig.update_layout(template="plotly_white",yaxis_title="Kumulatif (%)")
        st.plotly_chart(fig,use_container_width=True)
    st.write("Dua komponen pertama menjelaskan sekitar 98,01% variansi numerik pada output eksplorasi notebook.")
    st.warning("Catatan metodologi: PCA eksplorasi pada seluruh dataset di Pekan 4 hanya untuk memahami struktur data. Evaluasi prediktif dengan PCA dilakukan di dalam pipeline cross-validation pada Pekan 5 untuk mengurangi data leakage.")

# ---------------------------------------------------------
# HALAMAN 7: EVALUASI AKHIR
# ---------------------------------------------------------
elif page == "Evaluasi Akhir":
    st.subheader("Evaluasi Akhir Logistic Regression")
    st.write("Hasil evaluasi pada data testing terpisah sebanyak 1.409 baris. Nilai berikut sesuai dengan output notebook dan slide presentasi.")
    cols=st.columns(5)
    for col,(name,value) in zip(cols,final_metrics.items()):
        col.metric(name,f"{value:.2f}%")
    st.markdown("#### Confusion Matrix")
    fig=go.Figure(data=go.Heatmap(
        z=cm,x=["Prediksi: Tidak Churn","Prediksi: Churn"],
        y=["Aktual: Tidak Churn","Aktual: Churn"],
        text=cm,texttemplate="%{text}",colorscale="Blues",showscale=False
    ))
    fig.update_layout(template="plotly_white",xaxis_title="Prediksi model",yaxis_title="Kondisi aktual")
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("#### Makna setiap hasil")
    st.write("- **TN = 747:** pelanggan tidak churn diprediksi tidak churn.")
    st.write("- **FP = 288:** pelanggan tidak churn tetapi diprediksi churn.")
    st.write("- **FN = 81:** pelanggan churn tetapi tidak terdeteksi.")
    st.write("- **TP = 293:** pelanggan churn berhasil terdeteksi.")
    st.markdown("#### Interpretasi metrik")
    st.write("Recall 78,34% berarti model menangkap sebagian besar pelanggan yang benar-benar churn. Precision 50,43% berarti sekitar setengah dari prediksi churn model yang positif benar-benar churn, sehingga hasil prediksi perlu diverifikasi.")
    st.write("ROC-AUC 84,16% menunjukkan kemampuan model membedakan kelas churn dan tidak churn pada berbagai threshold cukup baik.")
    st.caption("Metrik ini bukan jaminan performa pada populasi pelanggan lain; validasi lanjutan tetap diperlukan.")

# ---------------------------------------------------------
# HALAMAN 8: MATERI PRESENTASI
# ---------------------------------------------------------
elif page == "Materi Presentasi":
    st.subheader("Materi Penjelasan Proyek")
    st.caption("Bagian ini merangkum isi PPT Presentasi Customer Churn Logistic Regression ke dalam materi yang dapat dibaca langsung.")
    sections = [
        ("1. Latar Belakang","Customer churn adalah kondisi ketika pelanggan berhenti menggunakan layanan. Churn dapat menurunkan pendapatan dan meningkatkan biaya akuisisi pelanggan baru. Machine Learning membantu mengidentifikasi pelanggan yang berisiko churn sehingga perusahaan dapat menyiapkan strategi retensi."),
        ("2. Tujuan dan Ruang Lingkup","Proyek bertujuan membangun model prediksi churn dan mengintegrasikannya ke aplikasi sederhana yang dapat diuji secara interaktif. Ruang lingkup meliputi analisis data, pemodelan, evaluasi, dan aplikasi prediksi."),
        ("3. Dataset","Dataset Telco Customer Churn berisi 7.043 baris pelanggan dan 21 kolom. Targetnya adalah Churn (Yes/No). Fitur mencakup demografi, layanan telepon/internet, kontrak, metode pembayaran, biaya bulanan, total biaya, dan lama berlangganan."),
        ("4. Alur Pengolahan Data","Alur dimulai dari data mentah, pembersihan, encoding, pembagian data, training, evaluasi, lalu integrasi ke aplikasi. Data latih dan data uji dipisahkan agar performa dapat diukur pada data yang tidak digunakan untuk pelatihan."),
        ("5. Preprocessing Data","Missing values diperiksa dan TotalCharges dikonversi menjadi numerik. Fitur kategorikal di-encoding, fitur numerik distandardisasi menggunakan StandardScaler di dalam pipeline, dan split dilakukan dengan stratifikasi target."),
        ("6. Exploratory Data Analysis (EDA)","EDA digunakan untuk memahami distribusi target serta karakteristik fitur numerik dan kategorikal. Distribusi target pada dataset adalah 73,46% tidak churn dan 26,54% churn. Ketidakseimbangan kelas perlu diperhatikan saat mengevaluasi model."),
        ("7. Perbandingan Model","Pada 5-fold cross-validation, Logistic Regression memiliki Recall 80,13% dan ROC-AUC 84,60%. KNN memiliki Accuracy 76,50%, sedangkan Decision Tree memiliki Recall 77,73%. Logistic Regression dipilih sebagai kandidat utama karena Recall dan ROC-AUC-nya tinggi."),
        ("8. Evaluasi Akhir Logistic Regression","Pada data uji, Logistic Regression memperoleh Accuracy 73,81%, Precision 50,43%, Recall 78,34%, F1-Score 61,36%, dan ROC-AUC 84,16%. Recall menunjukkan model menangkap banyak pelanggan churn, tetapi precision menunjukkan masih ada prediksi positif yang keliru."),
        ("9. Confusion Matrix","Dari 1.409 data uji, terdapat TN 747, FP 288, FN 81, dan TP 293. Artinya, 747 pelanggan non-churn dan 293 pelanggan churn terklasifikasi benar, sedangkan 288 false positive dan 81 false negative."),
        ("10. Contoh Hasil Prediksi","PPT menampilkan contoh pelanggan A yang tidak berpotensi churn dengan probabilitas 11,77%, serta pelanggan B yang berpotensi churn dengan probabilitas 80,51%. Perbedaan hasil mengikuti karakteristik pelanggan yang dimasukkan."),
        ("11. Kesimpulan","Model Logistic Regression berhasil dilatih dan dievaluasi pada data pelanggan telekomunikasi. Model memperoleh ROC-AUC 84,16% dan Recall 78,34%, tetapi Precision 50,43% menunjukkan masih diperlukan peningkatan. Model merupakan prototipe dan belum siap digunakan operasional tanpa validasi lanjutan.")
    ]
    for title,body in sections:
        with st.expander(title,expanded=False):
            st.write(body)
    st.markdown("#### Catatan konsistensi materi")
    st.info("Slide menyebut prototipe awal menggunakan Gradio, sedangkan aplikasi ini merupakan pengembangan antarmuka menjadi Streamlit. Angka evaluasi utama dipertahankan mengikuti notebook dan PPT.")

# ---------------------------------------------------------
# HALAMAN 9: TENTANG NOTEBOOK
# ---------------------------------------------------------
elif page == "Tentang Notebook":
    st.subheader("Pemetaan Materi Notebook Pekan 1–5")
    notebook_sections = [
        ("Pekan 1–3 — Pemeriksaan awal, data preparation, dan EDA","Pemeriksaan dataset, distribusi target, missing value, multikolinearitas, korelasi, ID unik, outlier, dan persiapan awal data."),
        ("Pekan 4 — Mitigasi 10 masalah kritis EDA dan PCA","Pemeriksaan skewness, missing values, multikolinearitas, class imbalance, korelasi, ID unik, outlier, multimodalitas, serta eksplorasi PCA."),
        ("Pekan 5 — Preprocessing dan pembangunan model","Pemisahan fitur numerik dan kategorikal, split stratified 80:20, imputasi, scaling, encoding, serta pelatihan Logistic Regression, KNN, dan Decision Tree."),
        ("5-Fold Cross-Validation","Membandingkan model pada data training dengan StratifiedKFold sebanyak lima fold dan metrik Accuracy, Precision, Recall, F1-Score, serta ROC-AUC."),
        ("Eksperimen PCA","Membandingkan pipeline model dengan dan tanpa PCA. Preprocessing berada di dalam pipeline cross-validation untuk mengurangi risiko data leakage."),
        ("Evaluasi dan simulasi prediksi","Mengukur model terpilih pada data testing, menyimpan pipeline model, memprediksi pelanggan contoh, dan menyediakan prototipe input pelanggan.")
    ]
    for title,body in notebook_sections:
        with st.expander(title):
            st.write(body)
    st.markdown("#### Catatan teknis model")
    st.write("File model joblib dari arsip awal dibuat dengan versi scikit-learn yang berbeda dari lingkungan pengembangan ini. Untuk menghindari error pemuatan model lintas versi, pipeline Logistic Regression dibangun ulang dari dataset yang disertakan menggunakan versi scikit-learn pada requirements aplikasi. Hasil evaluasi pada split 80:20 random_state=42 tetap cocok dengan angka notebook: Accuracy 73,81%, Precision 50,43%, Recall 78,34%, F1-Score 61,36%, ROC-AUC 84,16%.")
    st.write("File notebook asli tetap disertakan dalam folder `referensi/` sebagai sumber kode lengkap. Aplikasi ini menampilkan hasil dan penjelasan notebook dalam bentuk dashboard Streamlit; bukan mengeksekusi seluruh cell notebook setiap kali aplikasi dibuka.")

st.divider()
st.caption("Telco Customer Churn Prediction • Streamlit")
st.caption("Sumber notebook: Kaggle")
