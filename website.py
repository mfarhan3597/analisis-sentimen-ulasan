import streamlit as st
import joblib
import re
import pandas as pd

st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="wide"
)

# Memuat model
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


# Judul dashboard
st.title("📊 Analisis Sentimen Ulasan Produk")
st.write(
    "Aplikasi Machine Learning untuk mengklasifikasikan "
    "ulasan produk menjadi sentimen positif atau negatif."
)

st.divider()

# Ringkasan hasil model
col1, col2, col3 = st.columns(3)

col1.metric("Akurasi Terbaik", "95,18%")
col2.metric("F1-Score Macro", "95,16%")
col3.metric("Jumlah Dataset", "5.393")

st.divider()

# Tab dashboard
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

    # DATA HASIL EVALUASI
    data_model = pd.DataFrame({
        "Algoritma": [
            "Naive Bayes",
            "Logistic Regression",
            "Linear SVM"
        ],
        "Akurasi (%)": [94.16, 95.18, 95.00],
        "F1-Score Macro (%)": [94.13, 95.16, 94.98]
    })

    # 1. TABEL HASIL EVALUASI
    st.write("### 1. Tabel Hasil Evaluasi")

    st.dataframe(
        data_model,
        use_container_width=True,
        hide_index=True
    )

    # 2. GRAFIK AKURASI
    st.write("### 2. Grafik Perbandingan Akurasi")

    grafik_akurasi = data_model[
        ["Algoritma", "Akurasi (%)"]
    ].set_index("Algoritma")

    st.bar_chart(
        grafik_akurasi,
        horizontal=True
    )

    # 3. GRAFIK F1-SCORE
    st.write("### 3. Grafik Perbandingan F1-Score Macro")

    grafik_f1 = data_model[
        ["Algoritma", "F1-Score Macro (%)"]
    ].set_index("Algoritma")

    st.bar_chart(
        grafik_f1,
        horizontal=True
    )

    # 4. CROSS VALIDATION
    st.write("### 4. Hasil Cross Validation")

    data_cv = pd.DataFrame({
        "Algoritma": [
            "Naive Bayes",
            "Logistic Regression",
            "Linear SVM"
        ],
        "F1-Score CV (%)": [
            94.19,
            94.97,
            95.32
        ]
    })

    st.dataframe(
        data_cv,
        use_container_width=True,
        hide_index=True
    )

    grafik_cv = data_cv.set_index("Algoritma")

    st.bar_chart(
        grafik_cv,
        horizontal=True
    )

    # 5. CONFUSION MATRIX
    st.write("### 5. Confusion Matrix")

    st.caption(
        "Baris menunjukkan kelas aktual dan kolom menunjukkan "
        "kelas hasil prediksi."
    )

    confusion_matrices = {
        "Naive Bayes": [
            [545, 19],
            [44, 471]
        ],
        "Logistic Regression": [
            [546, 18],
            [34, 481]
        ],
        "Linear SVM": [
            [544, 20],
            [34, 481]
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

    # 6. KESIMPULAN
    st.write("### 6. Kesimpulan Perbandingan Model")

    st.success(
        "Logistic Regression merupakan model terbaik berdasarkan "
        "hasil pengujian dengan akurasi 95,18% dan "
        "F1-Score Macro 95,16%."
    )

    st.info(
        "Linear SVM memperoleh nilai F1-Score Cross Validation "
        "tertinggi sebesar 95,32%."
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