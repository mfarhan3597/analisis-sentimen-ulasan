import streamlit as st
import joblib
import re
import pandas as pd

st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="wide"
)

# Memuat model terbaik
model = joblib.load("model_sentimen_terbaik.pkl")

# Normalisasi kata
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


# JUDUL DASHBOARD
st.title("📊 Analisis Sentimen Ulasan Produk")

st.write(
    "Aplikasi Machine Learning untuk mengklasifikasikan "
    "ulasan produk menjadi sentimen positif atau negatif."
)

st.divider()

# RINGKASAN HASIL MODEL
col1, col2, col3 = st.columns(3)

col1.metric("Akurasi Terbaik", "94,82%")
col2.metric("F1-Score Macro", "94,79%")
col3.metric("Jumlah Data Bersih", "5.305")

st.divider()

# TAB DASHBOARD
tab1, tab2, tab3 = st.tabs([
    "🔍 Analisis Sentimen",
    "📊 Perbandingan Model",
    "ℹ️ Informasi Proyek"
])


# =====================================
# TAB 1: ANALISIS SENTIMEN
# =====================================

with tab1:
    st.subheader("Analisis Sentimen Ulasan Produk")

    ulasan = st.text_area(
        "Masukkan ulasan produk:",
        placeholder="Contoh: Barang bagus dan berfungsi dengan baik..."
    )

    if st.button("Analisis Sentimen"):
        if ulasan.strip():
            teks_bersih = preprocessing(ulasan)
            hasil = model.predict([teks_bersih])[0]

            if hasil == "Positive":
                st.success("Sentimen Positif 😊")
            else:
                st.error("Sentimen Negatif 😞")

            st.write("**Ulasan:**", ulasan)
            st.write("**Hasil prediksi:**", hasil)
        else:
            st.warning("Silakan masukkan ulasan terlebih dahulu.")


# =====================================
# TAB 2: PERBANDINGAN MODEL
# =====================================

with tab2:

    st.subheader("📊 Perbandingan Algoritma Machine Learning")

    # DATA EVALUASI TERBARU
    data_model = pd.DataFrame({
        "Algoritma": [
            "Naive Bayes",
            "Logistic Regression",
            "LinearSVC"
        ],
        "Accuracy (%)": [
            92.8369,
            94.8162,
            94.8162
        ],
        "Precision Macro (%)": [
            93.1166,
            95.0495,
            95.0245
        ],
        "Recall Macro (%)": [
            92.7024,
            94.7017,
            94.7086
        ],
        "F1 Macro (%)": [
            92.8010,
            94.7935,
            94.7948
        ],
        "CV F1 Macro (%)": [
            94.3431,
            94.7274,
            94.9421
        ]
    })

    st.write("### 1. Tabel Hasil Evaluasi")

    st.dataframe(
        data_model.round(2),
        use_container_width=True,
        hide_index=True
    )

    # GRAFIK AKURASI
    st.write("### 2. Grafik Perbandingan Akurasi")

    grafik_akurasi = data_model[
        ["Algoritma", "Accuracy (%)"]
    ].set_index("Algoritma")

    st.bar_chart(
        grafik_akurasi,
        horizontal=True
    )

    # GRAFIK F1 MACRO
    st.write("### 3. Grafik Perbandingan F1 Macro")

    grafik_f1 = data_model[
        ["Algoritma", "F1 Macro (%)"]
    ].set_index("Algoritma")

    st.bar_chart(
        grafik_f1,
        horizontal=True
    )

    # CROSS VALIDATION
    st.write("### 4. Hasil Cross Validation")

    data_cv = data_model[
        ["Algoritma", "CV F1 Macro (%)"]
    ]

    st.dataframe(
        data_cv.round(2),
        use_container_width=True,
        hide_index=True
    )

    grafik_cv = data_cv.set_index("Algoritma")

    st.bar_chart(
        grafik_cv,
        horizontal=True
    )

    # CONFUSION MATRIX
    st.write("### 5. Confusion Matrix")

    st.caption(
        "Baris menunjukkan kelas aktual dan kolom menunjukkan "
        "kelas hasil prediksi."
    )

    confusion_matrices = {
        "Naive Bayes": [
            [530, 20],
            [56, 455]
        ],
        "Logistic Regression": [
            [538, 12],
            [43, 468]
        ],
        "LinearSVC": [
            [537, 13],
            [42, 469]
        ]
    }

    for nama, nilai in confusion_matrices.items():

        st.write(f"**{nama}**")

        cm = pd.DataFrame(
            nilai,
            index=["Aktual Negative", "Aktual Positive"],
            columns=["Prediksi Negative", "Prediksi Positive"]
        )

        st.dataframe(
            cm,
            use_container_width=True
        )

    # PARAMETER TERBAIK
    st.write("### 6. Parameter Terbaik")

    parameter = pd.DataFrame({
        "Algoritma": [
            "Naive Bayes",
            "Logistic Regression",
            "LinearSVC"
        ],
        "Parameter": [
            "alpha = 0.5",
            "C = 10",
            "C = 1"
        ]
    })

    st.dataframe(
        parameter,
        use_container_width=True,
        hide_index=True
    )

    # KESIMPULAN
    st.write("### 7. Kesimpulan Perbandingan Model")

    st.success(
        "LinearSVC merupakan model terbaik berdasarkan "
        "F1 Macro pengujian sebesar 94,79%."
    )

    st.info(
        "LinearSVC juga memperoleh nilai Cross Validation "
        "F1 Macro tertinggi sebesar 94,94%."
    )


# =====================================
# TAB 3: INFORMASI PROYEK
# =====================================

with tab3:

    st.subheader("Informasi Proyek")

    st.markdown("""
    **Judul Proyek**

    Pengembangan Sistem Analisis Sentimen Ulasan Produk
    Menggunakan Perbandingan Algoritma Machine Learning Berbasis Web.

    **Dataset**

    PRDECT-ID Dataset dari Kaggle.

    **Jumlah Data Setelah Pembersihan**

    5.305 data.

    **Tahapan Pengolahan Data**

    1. Pengumpulan dataset.
    2. Pembersihan data dan penghapusan duplikat.
    3. Preprocessing teks.
    4. Ekstraksi fitur menggunakan TF-IDF.
    5. Pembagian data training dan testing.
    6. Pelatihan dan hyperparameter tuning.
    7. Evaluasi algoritma.
    8. Deployment aplikasi berbasis Streamlit.

    **Algoritma yang Dibandingkan**

    - Multinomial Naive Bayes
    - Logistic Regression
    - Linear Support Vector Machine (LinearSVC)

    **Model Terbaik**

    LinearSVC dengan parameter C = 1.

    **Teknologi**

    Python, Pandas, Scikit-learn, TF-IDF,
    Joblib, dan Streamlit.
    """)

st.divider()

st.caption(
    "Proyek Machine Learning Semester 7 | "
    "Analisis Sentimen Ulasan Produk"
)