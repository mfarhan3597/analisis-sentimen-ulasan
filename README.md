# Pengembangan Sistem Analisis Sentimen Ulasan Produk Menggunakan Perbandingan Algoritma Machine Learning Berbasis Web

## 1. Deskripsi Proyek

Proyek ini merupakan implementasi Machine Learning untuk melakukan klasifikasi sentimen pada ulasan produk berbahasa Indonesia menjadi dua kategori, yaitu Positive dan Negative.

Sistem dikembangkan menggunakan pendekatan CRISP-DM, mulai dari pemahaman data, preprocessing, pemodelan, evaluasi, hingga deployment aplikasi berbasis web menggunakan Streamlit.

## 2. Dataset

Dataset yang digunakan adalah **PRDECT-ID Dataset** yang diperoleh dari Kaggle.

- Jumlah data awal: 5.400 ulasan.
- Jumlah data setelah menghapus duplikasi: 5.393 ulasan.
- Jumlah kelas: 2 (Positive dan Negative).
- Fitur teks: Customer Review.
- Target klasifikasi: Sentiment.

## 3. Preprocessing Data

Tahapan preprocessing meliputi:

1. Menghapus data duplikat.
2. Mengubah teks menjadi huruf kecil (lowercase).
3. Membersihkan tanda baca dan karakter yang tidak diperlukan.
4. Melakukan normalisasi kata tidak baku.
5. Membersihkan spasi berlebih.
6. Melakukan ekstraksi fitur menggunakan TF-IDF.

## 4. Algoritma Machine Learning

Tiga algoritma dibandingkan dalam penelitian ini:

- Multinomial Naive Bayes.
- Logistic Regression.
- Support Vector Machine (SVM).

Hyperparameter tuning dilakukan menggunakan GridSearchCV dengan StratifiedKFold 5-fold Cross-Validation dan metrik F1 Macro.

## 5. Hasil Evaluasi

Hasil pengujian pada data test:

| Algoritma | Accuracy | F1 Macro |
|---|---:|---:|
| Naive Bayes | 94,16% | 94,13% |
| Logistic Regression | 95,18% | 95,16% |
| SVM | 95,00% | 94,98% |

Logistic Regression memperoleh hasil terbaik pada data test dengan Accuracy 95,18% dan F1 Macro 95,16%.

## 6. Model Terbaik

Model terbaik yang digunakan untuk aplikasi adalah Logistic Regression dengan parameter terbaik C = 10.

File model:
`model_sentimen_terbaik.pkl`

Model disimpan menggunakan Joblib dan mencakup pipeline TF-IDF serta klasifikasi.

## 7. Struktur File

- `website.py` — aplikasi web Streamlit.
- `model_sentimen_terbaik.pkl` — model Machine Learning terbaik.
- `model_sentimen.pkl` — file model dari versi proyek sebelumnya.
- `requirements.txt` — daftar dependensi Python.
- `hasil_evaluasi_model.csv` — hasil evaluasi algoritma.
- `hasil_hyperparameter_tuning.csv` — hasil tuning parameter.
- `grafik_perbandingan_model.png` — grafik perbandingan algoritma.

## 8. Menjalankan Aplikasi

Pastikan Python dan seluruh dependensi telah terpasang.

Instal dependensi:

```bash
pip install -r requirements.txt
```

Jalankan aplikasi:

```bash
streamlit run website.py
```

## 9. Teknologi yang Digunakan

- Python
- Pandas
- Scikit-learn
- NumPy
- SciPy
- Joblib
- Streamlit
- Git dan GitHub

## 10. Kesimpulan

Berdasarkan hasil perbandingan tiga algoritma Machine Learning, Logistic Regression menghasilkan performa terbaik pada data pengujian. Model tersebut kemudian digunakan dalam aplikasi web untuk membantu mengklasifikasikan sentimen ulasan produk secara otomatis.