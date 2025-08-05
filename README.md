# Project Portofolio: Klasifikasi Penyakit Paru Menggunakan Random Forest

## Ringkasan Proyek

Proyek ini adalah bagian dari portofolio Machine Learning yang berfokus pada klasifikasi penyakit paru-paru menggunakan algoritma **Random Forest**. Tujuan utama proyek ini adalah untuk membangun model prediktif yang dapat mengidentifikasi risiko penyakit paru berdasarkan berbagai faktor risiko yang relevan.

Proyek ini mencakup seluruh siklus Machine Learning, mulai dari analisis data eksploratif (EDA), pra-pemrosesan data, pembangunan model, evaluasi, hingga deployment sederhana menggunakan framework **Flask**.

## Dataset

Dataset yang digunakan, `predic_penyakit_paru.csv`, adalah data sintetik yang berisi informasi anonim tentang 30,000 individu. Dataset ini mencakup 9 fitur prediktor dan 1 variabel target:

* **Fitur:** `Usia`, `Jenis_Kelamin`, `Merokok`, `Bekerja`, `Rumah_Tangga`, `Aktivitas_Begadang`, `Aktivitas_Olahraga`, `Asuransi`, `Penyakit_Bawaan`.
* **Target:** `Hasil` (Ya/Tidak) - menunjukkan status penyakit paru.

**Catatan Khusus:**
Berdasarkan analisis data, ditemukan bahwa dalam dataset ini, perokok pasif memiliki probabilitas jauh lebih tinggi terkena penyakit paru-paru dibandingkan perokok aktif. Ini menunjukkan bahwa model yang dihasilkan sangat bergantung pada pola yang ada dalam data pelatihan.

## Metodologi

1.  **Eksplorasi Data (EDA):** Analisis statistik deskriptif dan visualisasi untuk memahami karakteristik data.
2.  **Pra-pemrosesan Data:** Mengubah variabel kategorikal menjadi numerik menggunakan `One-Hot Encoding` dan membagi data menjadi set pelatihan dan pengujian.
3.  **Pembangunan Model:** Membangun model klasifikasi dengan `RandomForestClassifier` dan melakukan *hyperparameter tuning* menggunakan `GridSearchCV` untuk mendapatkan performa terbaik.
4.  **Evaluasi Model:** Mengukur performa model menggunakan metrik seperti Akurasi, Presisi, Recall, F1-Score, Matriks Konfusi, dan Kurva ROC-AUC.
5.  **Deployment:** Membangun API sederhana menggunakan framework Flask untuk membuat model dapat diakses dan digunakan melalui web.

## Struktur Proyek

klasifikasi_penyakit_paru/
├── data/
│   └── raw/
│       └── predic_penyakit_paru.csv
├── notebooks/
│   └── klasifikasi_paru-RandomForest.ipynb (file Google Colab)
├── models/
│   └── random_forest_model.pkl
├── web_app/
│   ├── app.py
│   ├── templates/
│   │   └── index.html
│   
├── .gitignore
├── README.md
├── requirements.txt
└── LICENSE


## Cara Menjalankan Aplikasi Web (Flask)

1.  **Clone Repositori:**
    ```bash
    git clone https://github.com/ramdaani/klasifikasi_paru-RandomForestClassifier
    cd klasifikasi_penyakit_paru
    ```

2.  **Instal Dependencies:**
    Gunakan `requirements.txt` yang sudah disediakan untuk menginstal semua library yang dibutuhkan.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Jalankan Aplikasi Flask:**
    Navigasi ke folder `web_app/` dan jalankan `app.py`.
    ```bash
    cd web_app/
    python app.py
    ```

4.  **Akses Aplikasi:**
    Buka browser Anda dan kunjungi `http://127.0.0.1:5000` untuk mencoba prediksi.

## Hasil

Model Random Forest yang disetel memiliki performa yang baik dalam mengklasifikasikan penyakit paru pada dataset ini. Namun, penting untuk dicatat bahwa validitas model ini sangat bergantung pada kualitas dan representasi data pelatihan.
