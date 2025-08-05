from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import os

# Inisialisasi aplikasi Flask
app = Flask(__name__)

# ==============================================================================
# Memuat Model yang Sudah Dilatih
# ==============================================================================

# Path untuk file model Anda.
# '..' akan naik satu level dari folder 'web_app' ke root proyek,
# lalu masuk ke folder 'models'.
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'random_forest_model.pkl')

# Muat model saat aplikasi dimulai untuk menghindari loading berulang
try:
    model_pipeline = joblib.load(MODEL_PATH)
    print("Model Random Forest berhasil dimuat!")
except Exception as e:
    print(f"Error memuat model: {e}")
    # Jika model gagal dimuat, aplikasi tidak bisa berjalan dengan benar
    model_pipeline = None

# ==============================================================================
# Routing untuk Halaman Web
# ==============================================================================

# Routing untuk halaman utama (index.html)
# Halaman ini berisi formulir untuk input data
@app.route('/')
def home():
    return render_template('index.html')

# ==============================================================================
# Endpoint API untuk Prediksi
# ==============================================================================

# Endpoint untuk menerima data dari formulir dan membuat prediksi
@app.route('/predict', methods=['POST'])
def predict():
    if model_pipeline is None:
        return jsonify({"error": "Model tidak tersedia. Silakan periksa log server."}), 500

    try:
        # Menerima data input dari request JSON
        data = request.get_json(force=True)
        print(f"Data JSON yang diterima: {data}")

        # Mengkonversi data input ke DataFrame pandas
        # Nama kolom harus sama persis dengan yang digunakan saat training
        input_data = pd.DataFrame([data])
        print(f"DataFrame yang dibuat dari data: \n{input_data}")
        
        # Debugging: Cetak data input untuk memastikan formatnya benar
        print("Data Input:", input_data)

        # Melakukan prediksi menggunakan pipeline
        # Pipeline akan otomatis melakukan One-Hot Encoding dan prediksi
        prediction = model_pipeline.predict(input_data)[0]
        prediction_proba = model_pipeline.predict_proba(input_data)[0]

        # Mengubah hasil prediksi numerik (0 atau 1) menjadi label string
        result_label = 'Ya' if prediction == 1 else 'Tidak'
        
        # Menyusun respons dalam format JSON
        response = {
            'prediction': result_label,
            'probability_tidak_penyakit': round(prediction_proba[0], 4),
            'probability_ada_penyakit': round(prediction_proba[1], 4)
        }

        # Mengembalikan respons JSON
        return jsonify(response)

    except Exception as e:
        # Menangani error jika ada masalah saat prediksi
        print(f"Error saat prediksi: {e}")
        return jsonify({"error": str(e), "message": "Terjadi kesalahan saat memproses permintaan."}), 400

# ==============================================================================
# Menjalankan Aplikasi
# ==============================================================================

if __name__ == '__main__':
    # Pastikan aplikasi berjalan dalam mode debug saat pengembangan
    # Ganti debug=False saat deployment ke production
    app.run(debug=True)