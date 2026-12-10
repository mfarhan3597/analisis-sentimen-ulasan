import streamlit as st
import joblib

# Memuat model AI
model = joblib.load("model_sentimen.pkl")

# Konfigurasi halaman
st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Analisis Sentimen Ulasan Produk")
st.write(
    "Aplikasi ini menggunakan Machine Learning "
    "untuk mengklasifikasikan ulasan produk menjadi "
    "sentimen positif atau negatif."
)

st.divider()

ulasan = st.text_area(
    "Masukkan ulasan produk:",
    placeholder="Contoh: Barang bagus dan berfungsi dengan baik..."
)

if st.button("Analisis Sentimen"):
    if ulasan.strip():
        hasil = model.predict([ulasan])[0]

        if hasil == "Positive":
            st.success("Sentimen Positif 😊")
        else:
            st.error("Sentimen Negatif 😞")

        st.write("**Ulasan:**", ulasan)
        st.write("**Hasil prediksi:**", hasil)
    else:
        st.warning("Silakan masukkan ulasan terlebih dahulu.")
