# 🏦 Prediksi Deposito Nasabah Bank Menggunakan Multilayer Perceptron (MLP)
 
Model ini adalah implementasi *Machine Learning* menggunakan algoritma **Multilayer Perceptron (MLP)** untuk memprediksi apakah seorang nasabah bank akan setuju untuk membuka deposito berjangka berdasarkan data kampanye *telemarketing*.

## 📊 Tentang Dataset
Dataset yang digunakan adalah **Bank Marketing Dataset** yang bersumber dari [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing). 
Dataset ini memiliki tantangan berupa kelas yang tidak seimbang (*Imbalanced Data*), di mana mayoritas nasabah menolak tawaran deposito.

## 🛠️ Teknologi yang Digunakan
* **Python 3.x**
* **Scikit-Learn:** Untuk *preprocessing* data (StandardScaler, OneHotEncoder) dan pemodelan (MLPClassifier).
* **Imbalanced-Learn (SMOTE):** Untuk menyeimbangkan kelas data target (`yes` dan `no`) menggunakan data sintetis.
* **Pandas:** Untuk manipulasi dataset.
* **Matplotlib & Seaborn:** Untuk visualisasi hasil (*Loss Curve* dan *Confusion Matrix Heatmap*).

## 🚀 Cara Menjalankan Kode (PyCharm / Terminal)

Pastikan sudah menginstal semua *library* yang dibutuhkan berikut kemudian buka terminal dan jalankan:
   ```bash
   pip install pandas requests scikit-learn matplotlib seaborn imbalanced-learn