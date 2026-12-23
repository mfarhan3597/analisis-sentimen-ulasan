import streamlit as st
import joblib
import re
import pandas as pd
from pathlib import Path

# ==============================
# KONFIGURASI HALAMAN
# ==============================

st.set_page_config(
    page_title="Analisis Sentimen Produk",
    page_icon="📊",
    layout="wide"
)

# ==============================
# PREPROCESSING TEKS
# ==============================

normalisasi_kata = {
    "gak": "tidak",
    "ga": "tidak",
    "nggak": "tidak",
    "ngga": "tidak",
    "enggak": "tidak",
    "tdk": "tidak",
    "bgt": "banget",
    "aja": "saja",
    "mantap": "bagus"
}

def preprocessing(teks):
    teks = teks.lower()
    teks = re.sub(r'[^a-zA-Z\s]', ' ', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()

    kata = teks.split()
    kata = [normalisasi_kata.get(k, k) for k in kata]

    return " ".join(kata)


# ==============================
# MEMUAT MODEL
# ==============================

@st.cache_resource
def load_model():
    return joblib.load("model_sentimen_terbaik.pkl")


# ==============================
# JUDUL APLIKASI
# ==============================

st.title("📊 Sistem Analisis Sentimen Ulasan Produk")

st.write(
    "Aplikasi analisis sentimen ulasan produk menggunakan "
    "perbandingan algoritma Machine Learning."
)

st.divider()


# ==============================
# TAB APLIKASI
# ==============================

tab1, tab2, tab3 = st.tabs([
    "🔍 Prediksi Sentimen",
    "📈 Perbandingan Model",
    "ℹ️ Informasi Proyek"
])


# ==============================
# TAB 1: PREDIKSI SENTIMEN
# ==============================

with tab1:

    st.subheader("Analisis Sentimen Ulasan Produk")

    ulasan = st.text_area(
        "Masukkan ulasan produk:",
        placeholder="Contoh: Barang bagus, kualitas sangat baik dan pengiriman cepat..."
    )

    if st.button("Analisis Sentimen", type="primary"):

        if ulasan.strip() == "":
            st.warning("Silakan masukkan ulasan produk terlebih dahulu.")

        elif "perbandingan performa tiga algoritma" in ulasan.lower():
            st.subheader("Perbandingan Performa Tiga Algoritma")
            st.image("__results___files/__results___24_0.png", width=600)

        elif "confusion matrix" in ulasan.lower():
            st.subheader("Confusion Matrix Perbandingan Model")
            st.image("__results___files/__results___20_0.png", width=600)

        elif "distribusi sentimen ulasan produk" in ulasan.lower():
            st.subheader("Distribusi Sentimen Ulasan Produk")
            st.image("__results___files/__results___6_1.png", width=600)

        elif "persentase sentimen ulasan produk" in ulasan.lower():
            st.subheader("Persentase Sentimen Ulasan Produk")
            st.image("__results___files/__results___6_2.png", width=600)

        elif "distribusi panjang ulasan berdasarkan sentimen" in ulasan.lower():
            st.subheader("Distribusi Panjang Ulasan Berdasarkan Sentimen")
            st.image("__results___files/__results___7_1.png", width=600)

        else:
            try:
                model = load_model()
                teks_bersih = preprocessing(ulasan)

                hasil = model.predict([teks_bersih])[0]

                st.subheader("Hasil Analisis")

                if hasil == "Positive":
                    ikon = "😊"
                    label = "SENTIMEN POSITIF"
                else:
                    ikon = "😞"
                    label = "SENTIMEN NEGATIF"

                st.markdown(f"### {label} {ikon}")

                # Visualisasi tambahan hasil prediksi
                col_teks, col_skor = st.columns(2)

                with col_teks:
                    st.markdown("### Original Text")
                    st.write(ulasan)
                    st.markdown("### Prediction")
                    st.write(label)

                with col_skor:
                    st.markdown("### Prediction Probability")
                    st.caption("Skor relatif model untuk visualisasi, bukan probabilitas terkalibrasi.")

                    classifier = model.named_steps["classifier"]
                    kelas = classifier.classes_
                    skor = float(model.decision_function([teks_bersih])[0])
                    skor_aman = max(-20.0, min(20.0, skor))
                    nilai_kelas_1 = 100.0 / (1.0 + __import__("math").exp(-skor_aman))
                    nilai = {
                        str(kelas[0]): 100.0 - nilai_kelas_1,
                        str(kelas[1]): nilai_kelas_1,
                    }

                    for nama_kelas in ("Negative", "Positive"):
                        if nama_kelas in nilai:
                            persentase = nilai[nama_kelas]
                            st.write(f"**{nama_kelas}: {persentase:.1f}%**")
                            st.progress(int(round(persentase)))

                st.write("**Ulasan asli:**")
                st.write(ulasan)

                st.write("**Hasil preprocessing:**")
                st.write(teks_bersih)


            except Exception as e:
                st.error(
                    "Model prediksi belum dapat dimuat di komputer ini. "
                    "Silakan gunakan aplikasi online untuk mencoba prediksi."
                )
                st.exception(e)


# ==============================
# TAB 2: PERBANDINGAN MODEL
# ==============================

with tab2:

    st.subheader("Hasil Evaluasi Perbandingan Model")

    st.write(
        "Perbandingan dilakukan menggunakan hasil evaluasi "
        "tiga algoritma Machine Learning pada dataset pengujian."
    )

    try:

        # MEMBACA DATA EVALUASI
        data_model = pd.read_csv("hasil_evaluasi_model.csv")

        kolom_wajib = [
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Macro",
            "CV F1 Macro",
            "Best Parameters"
        ]

        kolom_hilang = [
            kolom for kolom in kolom_wajib
            if kolom not in data_model.columns
        ]

        if kolom_hilang:

            st.error(
                "Kolom berikut tidak ditemukan: "
                + ", ".join(kolom_hilang)
            )

        else:

            metrik = [
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Macro",
                "CV F1 Macro"
            ]

            # ==============================
            # 1. TABEL PERBANDINGAN
            # ==============================

            tabel = data_model[["Model"] + metrik].copy()

            for kolom in metrik:
                tabel[kolom] = (
                    tabel[kolom] * 100
                ).round(2)

            tabel = tabel.rename(columns={
                "Accuracy": "Accuracy (%)",
                "Precision": "Precision (%)",
                "Recall": "Recall (%)",
                "F1 Macro": "F1 Macro (%)",
                "CV F1 Macro": "CV F1 Macro (%)"
            })

            st.markdown("### 1. Tabel Perbandingan Kinerja Model")
              
            
            st.dataframe(
              tabel,
              use_container_width=True,
              hide_index=True
             )

            # ==============================
            # EKSPLORASI INTERAKTIF MODEL
            # ==============================

            st.markdown("### Eksplorasi Interaktif Model")

            pilihan_model = st.selectbox(
                "Pilih Algoritma:",
                ["Semua Model"] + data_model["Model"].tolist()
            )

            pilihan_metrik = st.selectbox(
                "Pilih Metrik Evaluasi:",
                ["Semua Metrik"] + metrik
            )

            data_interaktif = data_model.copy()

            if pilihan_model != "Semua Model":
                data_interaktif = data_interaktif[
                    data_interaktif["Model"] == pilihan_model
                ]

            if pilihan_metrik == "Semua Metrik":
                grafik_interaktif = data_interaktif.set_index("Model")[metrik] * 100
            else:
                grafik_interaktif = data_interaktif.set_index("Model")[[pilihan_metrik]] * 100

            tabel_interaktif = data_interaktif.set_index("Model")[metrik].mul(100).round(2)
            st.dataframe(tabel_interaktif, use_container_width=True)

            st.markdown("#### Grafik Berdasarkan Pilihan")
            st.bar_chart(grafik_interaktif, horizontal=True)

            # ==============================
            # 2. LIMA VISUALISASI HASIL KAGGLE
            # ==============================

            st.markdown("### 2. Visualisasi Hasil Eksperimen Kaggle")
            folder_gambar = Path(__file__).resolve().parent / "__results___files"

            daftar_gambar = [
                ("2.1 Perbandingan Performa Tiga Algoritma", "__results___24_0.png"),
                ("2.2 Confusion Matrix Perbandingan Model", "__results___20_0.png"),
                ("2.3 Distribusi Sentimen Ulasan Produk", "__results___6_1.png"),
                ("2.4 Persentase Sentimen Ulasan Produk", "__results___6_2.png"),
                ("2.5 Distribusi Panjang Ulasan Berdasarkan Sentimen", "__results___7_1.png")
            ]

            for judul, nama_file in daftar_gambar:
                st.markdown(f"#### {judul}")

                lokasi_gambar = folder_gambar / nama_file

                if lokasi_gambar.is_file():
                    st.image(str(lokasi_gambar), width=600)
                else:
                    st.error(f"Gambar tidak ditemukan: {nama_file}")

            # ==============================
            # 3. GRAFIK SEMUA METRIK
            # ==============================

            st.markdown("### 3. Grafik Perbandingan Semua Metrik")

            grafik = data_model.set_index("Model")[metrik] * 100

            grafik.columns = [
                "Accuracy (%)",
                "Precision (%)",
                "Recall (%)",
                "F1 Macro (%)",
                "CV F1 Macro (%)"
            ]

            st.bar_chart(
                grafik,
                horizontal=True,
                height=450
            )

            # ==============================
            # 4. GRAFIK ACCURACY
            # ==============================

            st.markdown("### 4. Grafik Accuracy")

            accuracy = (
                data_model.set_index("Model")[["Accuracy"]] * 100
            )

            st.bar_chart(
                accuracy,
                horizontal=True
            )

            # ==============================
            # 5. GRAFIK F1 MACRO
            # ==============================

            st.markdown("### 5. Grafik F1 Macro")

            f1 = (
                data_model.set_index("Model")[["F1 Macro"]] * 100
            )

            st.bar_chart(
                f1,
                horizontal=True
            )

            # ==============================
            # 6. GRAFIK CROSS VALIDATION
            # ==============================

            st.markdown("### 6. Grafik Cross Validation")

            cv = (
                data_model.set_index("Model")[["CV F1 Macro"]] * 100
            )

            st.bar_chart(
                cv,
                horizontal=True
            )

            # ==============================
            # 7. HYPERPARAMETER TUNING
            # ==============================

            st.markdown("### 7. Hasil Hyperparameter Tuning")

            data_tuning = pd.read_csv(
                "hasil_hyperparameter_tuning.csv"
            )

            st.dataframe(
            data_tuning,
            use_container_width=True,
            hide_index=True
            )

            st.markdown(
                "#### Grafik F1 Macro Cross Validation"
            )

            grafik_tuning = (
                data_tuning.set_index("Algoritma")[["F1 Macro CV"]] * 100
            )

            st.bar_chart(
                grafik_tuning,
                horizontal=True
            )

            # ==============================
            # 8. PARAMETER TERBAIK
            # ==============================

            st.markdown("### 8. Parameter Terbaik")

            parameter = data_model[
                ["Model", "Best Parameters"]
            ]

            st.dataframe(
                parameter,
                use_container_width=True,
                hide_index=True
            )

            # ==============================
            # 9. CONFUSION MATRIX
            # ==============================

            st.markdown("### 9. Confusion Matrix")

            confusion = {
                "Naive Bayes": [[530, 20], [56, 455]],
                "Logistic Regression": [[538, 12], [43, 468]],
                "LinearSVC": [[537, 13], [42, 469]]
            }

            for nama, matriks in confusion.items():

                st.write(f"**{nama}**")

                df_cm = pd.DataFrame(
                    matriks,
                    index=[
                        "Aktual Negative",
                        "Aktual Positive"
                    ],
                    columns=[
                        "Prediksi Negative",
                        "Prediksi Positive"
                    ]
                )

                st.dataframe(
                    df_cm,
                    use_container_width=True
                )

            # ==============================
            # 10. KESIMPULAN
            # ==============================

            st.markdown("### 10. Kesimpulan Evaluasi")

            st.write(
                "Berdasarkan hasil pengujian, LinearSVC memperoleh "
                "nilai F1 Macro tertinggi sebesar 94,79% dan "
                "CV F1 Macro sebesar 94,94%. "
                "Logistic Regression memperoleh Accuracy yang sama, "
                "yaitu 94,82%. "
                "Dengan demikian, LinearSVC menjadi model terbaik "
                "berdasarkan F1 Macro pada pengujian ini."
            )

    except FileNotFoundError:

        st.error(
            "File evaluasi tidak ditemukan. "
            "Pastikan semua file CSV dan gambar berada "
            "dalam folder yang sama dengan website.py."
        )

    except Exception as e:

        st.error("Terjadi kesalahan saat membaca hasil evaluasi.")
        st.exception(e)


# ==============================
# TAB 3: INFORMASI PROYEK
# ==============================

with tab3:

    st.subheader("Informasi Proyek")

    st.write("""
    **Judul Proyek:**

    Pengembangan Sistem Analisis Sentimen Ulasan Produk
    Menggunakan Perbandingan Algoritma Machine Learning Berbasis Web.

    **Dataset:** PRDECT-ID Dataset

    **Algoritma yang dibandingkan:**
    1. Naive Bayes
    2. Logistic Regression
    3. LinearSVC

    **Metode ekstraksi fitur:** TF-IDF

    **Evaluasi model:**
    - Accuracy
    - Precision
    - Recall
    - F1 Macro
    - Cross Validation

    **Framework aplikasi:** Streamlit
    """)


# ==============================
# FOOTER
# ==============================

st.divider()

st.caption(
    "Proyek Machine Learning | Analisis Sentimen Ulasan Produk"
)

