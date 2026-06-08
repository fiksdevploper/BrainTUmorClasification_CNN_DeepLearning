# 🧠 Brain Tumor Classification — CNN & Transfer Learning (MobileNetV2)

Proyek deep learning untuk mendeteksi dan mengklasifikasikan tumor otak dari citra MRI menggunakan Convolutional Neural Network (CNN) berbasis Transfer Learning dengan arsitektur **MobileNetV2**.

---

## 📋 Deskripsi

Model ini dilatih untuk melakukan klasifikasi biner pada gambar MRI otak:
- **YES** — Terdapat tumor otak
- **NO** — Tidak terdapat tumor otak

Dataset terdiri dari **253 gambar MRI** (155 YES, 98 NO), dibagi menjadi 80% training dan 20% validasi.

---

## 📊 Hasil Evaluasi

| Metrik | Nilai |
|--------|-------|
| **Akurasi Validasi** | **90.00%** |
| **Loss Validasi** | 0.1791 |

### Classification Report

| Kelas | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Normal (No) | 0.85 | 0.89 | 0.87 | 19 |
| Tumor (Yes) | 0.93 | 0.90 | 0.92 | 31 |
| **Accuracy** | | | **0.90** | **50** |

---

## 🏗️ Arsitektur Model

```
MobileNetV2 (pre-trained ImageNet, frozen)
    ↓
GlobalAveragePooling2D
    ↓
Dense(128, activation='relu')
    ↓
Dropout(0.2)
    ↓
Dense(1, activation='sigmoid')   ← output biner
```

**Konfigurasi training:**
- Optimizer: `Adam`
- Loss: `Binary Crossentropy`
- Input size: `150×150×3`
- Batch size: `32`
- Max epochs: `30` (dengan Early Stopping)
- Early Stopping patience: `5` (restore best weights)
- ReduceLROnPlateau: factor `0.5`, patience `3`, min_lr `1e-6`

---

## 📁 Struktur Dataset

```
Dataset Brain Tumor/
├── yes/    ← 155 gambar MRI (tumor positif)
└── no/     ← 98 gambar MRI (tumor negatif)
```

Dataset disimpan di Google Drive dan dimuat via `google.colab.drive`.

---

## 🛠️ Tech Stack

| Library | Versi |
|---------|-------|
| Python | 3.x |
| TensorFlow / Keras | 2.20.0 |
| NumPy | latest |
| OpenCV (`cv2`) | latest |
| Matplotlib | latest |
| Scikit-learn | latest |
| Seaborn | latest |

---

## 🚀 Cara Menjalankan

### 1. Buka di Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/fiksdevploper/BrainTUmorClasification_CNN_DeepLearning/blob/main/Brain_Tumor_Detection.ipynb)

### 2. Mount Google Drive & Siapkan Dataset
```python
from google.colab import drive
drive.mount('/content/drive')

DATASET_PATH = '/content/drive/MyDrive/Dataset Brain Tumor'
```

Pastikan struktur folder dataset sudah sesuai (hanya folder `yes/` dan `no/` di dalam root dataset).

### 3. Jalankan Semua Cell
Notebook akan otomatis:
1. Import library
2. Load & preprocessing dataset
3. Membangun model Transfer Learning (MobileNetV2)
4. Melatih model dengan Early Stopping
5. Mengevaluasi performa (akurasi, loss, confusion matrix, classification report)
6. Menyimpan model

### 4. Simpan & Load Model
```python
# Simpan
model.save('model_klasifikasi_gambar.keras')

# Load
from tensorflow.keras.models import load_model
model = load_model('model_klasifikasi_gambar.keras')
```

### 5. Prediksi Gambar Baru
```python
from google.colab import files
uploaded = files.upload()

for nama_file in uploaded.keys():
    prediksi_gambar(nama_file, model)
```

---

## 📈 Training Curve

Model konvergen pada epoch ke-16 (best checkpoint) sebelum Early Stopping di epoch ke-21.

- Training accuracy: ~99.5%
- Validation accuracy: ~90%
- Tidak terjadi overfitting ekstrem berkat transfer learning + dropout

---

## ⚠️ Catatan

- Dataset tergolong **kecil** (253 gambar) — augmentasi data dapat meningkatkan performa lebih jauh.
- Gunakan **GPU runtime** di Google Colab untuk mempercepat training (Runtime → Change runtime type → T4 GPU).
- Model ini untuk tujuan **akademis/penelitian**, bukan diagnosis klinis.

---

## 👤 Author

**fiksdevploper**
- GitHub: [@fiksdevploper](https://github.com/fiksdevploper)

---

## 📄 License

Repository ini dibuat untuk keperluan pembelajaran deep learning dan computer vision di bidang medis.
