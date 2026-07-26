# Mushroom Classification with Logistic Regression

Proyek ini mengklasifikasikan jamur sebagai **edible** (aman dimakan) atau **poisonous** (beracun) berdasarkan 22 ciri fisik, menggunakan dataset Mushroom dari UCI Machine Learning Repository (8.124 sampel).

## Dataset

Sumber: [UCI Mushroom Dataset](https://archive.ics.uci.edu/dataset/73/mushroom)

Dataset berisi deskripsi hipotetis dari 23 spesies jamur berinsang dalam keluarga Agaricus dan Lepiota. Setiap sampel diklasifikasikan sebagai *edible* atau *poisonous* (termasuk yang tidak direkomendasikan dimakan).

## Tools & Library

- Python
- pandas — manipulasi data
- scikit-learn — modeling & evaluasi
- matplotlib, seaborn — visualisasi

## Langkah Pengerjaan

1. **Load & eksplorasi data** — membaca 8.124 baris, 23 kolom data mentah
2. **Data cleaning** — menangani missing value yang ditandai karakter `?` pada kolom `stalk-root` (2.480 baris), diganti menjadi kategori `"unknown"`
3. **Cek class balance** — distribusi kelas edible (51.8%) vs poisonous (48.2%), tergolong seimbang
4. **Feature encoding** — mengubah 22 kolom kategorikal menjadi numerik menggunakan One-Hot Encoding (menghasilkan 117 fitur)
5. **Train-test split** — 80% data training (6.499 baris), 20% data testing (1.625 baris)
6. **Training model** — Logistic Regression (`max_iter=1000`)
7. **Evaluasi model** — accuracy, classification report, confusion matrix
8. **Visualisasi** — confusion matrix heatmap & feature importance

## Hasil

- **Akurasi:** 100%
- **Precision, Recall, F1-score:** 1.00 untuk kedua kelas
- **Confusion Matrix:** 0 kesalahan klasifikasi (0 false negative — tidak ada jamur beracun yang salah diprediksi aman)

## Insight

Model berhasil memisahkan kelas edible dan poisonous secara sempurna, menunjukkan bahwa kombinasi ciri fisik jamur (terutama fitur seperti odor/bau) memiliki korelasi yang sangat kuat dengan tingkat keamanan konsumsinya.

## Cara Menjalankan

```bash
pip install -r requirements.txt
python mushroom_classification.py
```
