import pandas as pd
import numpy as np
import joblib
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

# Abaikan peringatan konvergensi (karena max_iter tinggi)
warnings.filterwarnings('ignore', category=UserWarning)

# ===============================================================
# 1. PATH & KONSTANTA
# ===============================================================
FILE_PATH = "./5_hasil_fitur/fitur_HOG_GLCM_DARI_SEGMENTASI.csv"
MODEL_SAVE_PATH = "./6_model_tersimpan/"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

FEATURE_COLS = ["HOG_mean", "HOG_std", "Contrast", "Homogeneity", "Energy", "Correlation"]
TARGET_COL = "Label"

print("Memulai skrip 5_latih_model_jst.py (KEMBALI KE VERSI 87%)...")

# ===============================================================
# 2. LOAD & PERSIAPAN DATA (CARA PALING AMAN)
# ===============================================================
print(f"Membaca data dari: {FILE_PATH}")
try:
    df = pd.read_csv(FILE_PATH)
except FileNotFoundError:
    print(f"❌ KESALAHAN: File CSV tidak ditemukan di {FILE_PATH}")
    sys.exit() 
except pd.errors.EmptyDataError:
    print(f"❌ KESALAHAN: File CSV di {FILE_PATH} kosong.")
    sys.exit() 

df[TARGET_COL] = df["Kategori"].map({"BUATAN_AI": 1, "BUKAN_BUATAN_AI": 0})

if df[FEATURE_COLS].isnull().values.any() or df[TARGET_COL].isnull().values.any():
    print("❌ KESALAHAN: Ada data yang hilang (null/NaN) di dalam CSV.")
    df = df.dropna(subset=FEATURE_COLS + [TARGET_COL])

X = df[FEATURE_COLS]
y = df[TARGET_COL]

print(f"Data berhasil dimuat: {len(X)} baris.")

# ===============================================================
# 3. SPLIT DATA
# ===============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
print(f"Data di-split: {len(X_train)} latih, {len(X_test)} tes.")

# ===============================================================
# 4. SCALING FITUR (SANGAT PENTING)
# ===============================================================
print("Melakukan Scaling Fitur (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ===============================================================
# 5. LATIH MODEL JST (MLP) - VERSI ASLI ANDA
# ===============================================================
print("Melatih model JST (MLP) dengan setelan ASLI (87%)...")

# ✏️ MENGEMBALIKAN SETELAN ASLI ANDA DARI COLAB
jst = MLPClassifier(
    hidden_layer_sizes=(50, 25),  # <-- Ini setelan asli Anda
    max_iter=10000,               # <-- Ini setelan asli Anda
    activation='relu',       
    solver='adam',           
    random_state=42,
    alpha=0.0001                  # <-- Ini setelan asli Anda
    # Kita tidak pakai early_stopping di sini, biarkan berjalan penuh
)
    
jst.fit(X_train_scaled, y_train)

print("Model JST selesai dilatih.")

# ===============================================================
# 6. EVALUASI MODEL
# ===============================================================
y_pred_jst = jst.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred_jst)
    
print("\n" + "="*50)
print(f"🎯 Akurasi JST (MLP) di data Tes: {acc*100:.2f}%")
print("="*50)

if acc < 0.8: # Kita targetkan 80+
    print("\n⚠️ PERINGATAN: Akurasi masih rendah! Ini aneh.")
else:
    print("\n✅ Akurasi terlihat normal! (Seharusnya ~87%)")

print("\n📊 Classification Report (JST):")
print(classification_report(y_test, y_pred_jst, target_names=["Bukan AI", "Buatan AI"]))

# Simpan Confusion Matrix
cm = confusion_matrix(y_test, y_pred_jst)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=["Prediksi Bukan AI", "Prediksi Buatan AI"], 
            yticklabels=["Aktual Bukan AI", "Aktual Buatan AI"])
plt.title("Confusion Matrix - JST (MLP)")
plt.savefig(os.path.join(MODEL_SAVE_PATH, "confusion_matrix.png"))
print(f"Confusion matrix disimpan di: {MODEL_SAVE_PATH}")

# ===============================================================
# 7. SIMPAN ASET (MODEL & SCALER)
# ===============================================================
print("\nMenyimpan model dan scaler...")
joblib.dump(jst, os.path.join(MODEL_SAVE_PATH, "sistem_model_jst.joblib"))
joblib.dump(scaler, os.path.join(MODEL_SAVE_PATH, "sistem_scaler.joblib"))

print(f"✅ Model & Scaler tersimpan di folder: {MODEL_SAVE_PATH}")