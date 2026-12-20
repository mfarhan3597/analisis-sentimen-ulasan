import streamlit as st
import joblib
import re
import pandas as pd

# =====================================
# KONFIGURASI HALAMAN
# =====================================

st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="wide"
)

# =====================================
# MEMUAT MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("model_sentimen_terbaik.pkl")

model = load_model()

# =====================================
# PREPROCESSING TEKS
# =====================================

normalisasi_kata = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "enggak": "tidak",
    "ngga": "tidak",
    "tdk": "tidak",
    "yg": "yang",
    "dgn": "dengan",
    "aja": "saja",
    "udah": "sudah",
    "blm": "belum",
    "bgt": "banget",
    "krn": "karena",
    "dr": "dari"
}

def preprocessing(teks):
    teks = teks.lower()
    teks = re.sub(r'[^a-zA-Z0-9\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()

    kata = teks.split()
    kata_normal = [
        normalisasi_kata.get(k, k) for k in kata
    ]

    return ' '.join(kata_normal)

# =====================================
# HEADER
# =====================================

st.title("📊 Dashboard Analisis Sentimen Ulasan Produk")

st.write(
    "Sistem Machine Learning untuk mengklasifikasikan "
    "ulasan produk menjadi sentimen positif atau negatif."
)

st.caption(
    "Dataset PRDECT-ID | TF-IDF | Perbandingan 3 Algoritma"
)

st.divider()

# =====================================
# RINGKASAN HASIL MODEL
# =====================================

st.subheader("📈 Ringkasan Hasil Evaluasi")

col1, col2, col3 = st.columns(3)

col1.metric("Akurasi Terbaik", "95,18%")
col2.metric("F1-Score Macro", "95,16%")
col3.metric("Dataset Setelah Pembersihan", "5.393")

st.caption(
    "Model terbaik berdasarkan hasil pengujian adalah "
    "Logistic Regression dengan parameter C = 10."
)

st.divider()

# =====================================
# MENU DASHBOARD
# =====================================

tab1, tab2, tab3 = st.tabs([
    "🔍 Analisis Sentimen",
    "📊 Perbandingan Model",
    "ℹ️ Informasi Proyek"
])

# =====================================
# TAB 1: ANALISIS SENTIMEN
# =====================================

with tab1:

    st.subheader("🔍 Prediksi Sentimen Ulasan")

    ulasan = st.text_area(
        "Masukkan ulasan produk:",
        placeholder=(
            "Contoh: Barang bagus, kualitas baik "
            "dan pengiriman cepat..."
        ),
        height=130
    )

    if st.button("Analisis Sentimen", type="primary"):

        if ulasan.strip():

            teks_bersih = preprocessing(ulasan)
            hasil = model.predict([teks_bersih])[0]

            st.write("### Hasil Analisis")

            if hasil == "Positive":
                st.success("😊 Sentimen Positif")
            else:
                st.error("😟 Sentimen Negatif")

            st.write("**Ulasan:**", ulasan)
            st.write("**Hasil prediksi:**", hasil)

        else:
            st.warning("Silakan masukkan ulasan terlebih dahulu.")

# =====================================
# TAB 2: PERBANDINGAN MODEL
# =====================================

with tab2:

    st.subheader("📊 Perbandingan Algoritma Machine Learning")

    data_model = pd.DataFrame({
        "Algoritma": [
            "Naive Bayes",
            "Logistic Regression",
            "Linear SVM"
        ],
        "Akurasi (%)": [
            94.16,
            95.18,
            95.00
        ],
        "F1-Score Macro (%)": [
            94.13,
            95.16,
            94.98
        ]
    })

    st.write("**Tabel hasil evaluasi model:**")

    st.dataframe(
        data_model,
        use_container_width=True,
        hide_index=True
    )

    st.write("**Grafik perbandingan akurasi:**")

    grafik = data_model.set_index("Algoritma")[
        ["Akurasi (%)"]
    ]

    st.bar_chart(grafik)

    st.info(
        "Logistic Regression memperoleh akurasi pengujian "
        "tertinggi sebesar 95,18% dan F1-Score Macro 95,16%."
    )

# =====================================
# TAB 3: INFORMASI PROYEK
# =====================================

with tab3:

    st.subheader("ℹ️ Informasi Proyek")

    st.markdown("""
    **Judul Proyek**

    Pengembangan Sistem Analisis Sentimen Ulasan Produk
    Menggunakan Perbandingan Algoritma Machine Learning Berbasis Web.

    **Dataset**

    PRDECT-ID Dataset dari Kaggle.

    **Tahapan Pengolahan Data**

    1. Pengumpulan dataset.
    2. Pembersihan data dan penghapusan duplikat.
    3. Preprocessing teks.
    4. Ekstraksi fitur menggunakan TF-IDF.
    5. Pembagian data training dan testing.
    6. Pelatihan dan tuning model.
    7. Evaluasi algoritma.
    8. Deployment aplikasi berbasis Streamlit.

    **Algoritma yang Dibandingkan**

    - Multinomial Naive Bayes
    - Logistic Regression
    - Linear Support Vector Machine

    **Algoritma Terbaik**

    Logistic Regression dengan parameter C = 10.

    **Teknologi**

    Python, Pandas, Scikit-learn, TF-IDF,
    Joblib, dan Streamlit.
    """)

st.divider()

st.caption(
    "Proyek Machine Learning Semester 7 | "
    "Analisis Sentimen Ulasan Produk"
)