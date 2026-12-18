
import streamlit as st
import joblib
import re

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="centered"
)

# Memuat model terbaik
model = joblib.load("model_sentimen_terbaik.pkl")

# Preprocessing teks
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


# Tampilan website
st.title("📊 Analisis Sentimen Ulasan Produk")

st.write(
    "Aplikasi Machine Learning untuk "
    "mengklasifikasikan ulasan produk menjadi "
    "sentimen positif atau negatif."
)

st.divider()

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
