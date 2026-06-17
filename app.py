import os
import cv2
import numpy as np
import joblib
import sys
import warnings
from mtcnn.mtcnn import MTCNN
from skimage.feature import hog, graycomatrix, graycoprops
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename

# =============================================
# 1. INISIALISASI APLIKASI & ASET
# =============================================
print("Memulai aplikasi Flask...")
warnings.filterwarnings('ignore')

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
ASSET_PATH = "./6_model_tersimpan/"
MODEL_JST_PATH = os.path.join(ASSET_PATH, "sistem_model_jst.joblib")
SCALER_PATH = os.path.join(ASSET_PATH, "sistem_scaler.joblib")
TARGET = 256

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

print("Memuat model JST, Scaler, dan MTCNN... (Mohon tunggu)")
try:
    MODEL_JST = joblib.load(MODEL_JST_PATH)
    SCALER = joblib.load(SCALER_PATH)
    DETECTOR = MTCNN()
    print("✅ Model, Scaler, dan MTCNN berhasil dimuat.")
except Exception as e:
    print(f"❌ GAGAL MEMUAT ASET: {e}")
    sys.exit()

# =============================================
# 2. KUMPULAN FUNGSI (Toolbox)
# =============================================
# (Tidak ada perubahan di semua fungsi helper ini)
def extract_frames_from_video(video_path, num_frames=3):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < num_frames: positions = [int(i) for i in np.linspace(0, total - 1, total)]
    else: positions = [0, total // 2, total - 2]
    frames = []
    for pos in positions:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ret, frame = cap.read()
        if ret: frames.append(frame)
    cap.release()
    return frames

def center_crop_square(img, target=256):
    H, W = img.shape[:2]; side = min(H, W)
    y0 = max(0, (H - side)//2); x0 = max(0, (W - side)//2)
    roi = img[y0:y0+side, x0:x0+side]
    if side != target: roi = cv2.resize(roi, (target, target), interpolation=cv2.INTER_AREA)
    return roi

def safe_crop(img, x, y, w, h, margin_ratio=0.2):
    H, W = img.shape[:2]; mx = int(w * margin_ratio); my = int(h * margin_ratio)
    x0 = max(0, x - mx); y0 = max(0, y - my)
    x1 = min(W, x + w + mx); y1 = min(H, y + h + my)
    return img[y0:y1, x0:x1]

def segment_face_or_center(detector, img, target=256, min_conf=0.9, margin_ratio=0.2):
    if img is None or img.size == 0: return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    dets = detector.detect_faces(img_rgb)
    best = None; best_area = 0
    if dets:
        for d in dets:
            conf = d.get('confidence', 0.0)
            if conf < min_conf: continue
            x, y, w, h = d['box']; area = max(0, w) * max(0, h)
            if area > best_area: best = (x, y, w, h); best_area = area
    if best is not None:
        x, y, w, h = best
        face = safe_crop(img, x, y, w, h, margin_ratio=margin_ratio)
        return center_crop_square(face, target=target)
    else:
        return center_crop_square(img, target=target)

def extract_hog_glcm_features(img):
    if len(img.shape) > 2 and img.shape[2] == 3: gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else: gray = img
    if gray.shape != (TARGET, TARGET): gray = cv2.resize(gray, (TARGET, TARGET), interpolation=cv2.INTER_AREA)
    hog_feat, _ = hog(gray, orientations=9, pixels_per_cell=(16,16),
                      cells_per_block=(2,2), block_norm='L2-Hys',
                      visualize=True, feature_vector=True)
    hog_mean = hog_feat.mean(); hog_std  = hog_feat.std()
    glcm = graycomatrix(gray, distances=[1], angles=[0],
                        levels=256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0,0]; homogeneity = graycoprops(glcm, 'homogeneity')[0,0]
    energy = graycoprops(glcm, 'energy')[0,0]; correlation = graycoprops(glcm, 'correlation')[0,0]
    return [hog_mean, hog_std, contrast, homogeneity, energy, correlation]


# ✏️ --- PERUBAHAN 1: Modifikasi fungsi `run_system_prediction` ---
def run_system_prediction(video_path, detector, scaler, model_jst):
    """
    Pipeline LENGKAP untuk 1 video.
    Output: (prediksi, keyakinan) -> (0 atau 1, persentase)
            atau (None, None) jika gagal
    """
    try:
        print(f"1. Mengekstrak frame dari {video_path}...")
        frames = extract_frames_from_video(video_path, num_frames=3)
        if not frames: return None, None

        print(f"2. Memproses {len(frames)} frame...")
        all_frame_features = []
        for i, frame in enumerate(frames, 1):
            roi = segment_face_or_center(detector, frame, target=TARGET)
            if roi is None: continue
            features = extract_hog_glcm_features(roi)
            all_frame_features.append(features)
        
        if not all_frame_features: return None, None
        
        print("3. Scaling dan Prediksi...")
        final_features = np.mean(all_frame_features, axis=0)
        final_features_scaled = scaler.transform(final_features.reshape(1, -1))
        
        # ✏️ Ganti .predict() menjadi .predict_proba()
        # probabilities = [[prob_kelas_0, prob_kelas_1]]
        probabilities = MODEL_JST.predict_proba(final_features_scaled)
        
        probs = probabilities[0]       # -> [prob_kelas_0, prob_kelas_1]
        prediction = np.argmax(probs)  # -> 0 atau 1
        confidence = probs[prediction] # -> Ambil probabilitas dari kelas pemenang
        
        return prediction, confidence # Kembalikan DUA nilai

    except Exception as e:
        print(f"Terjadi error pada pipeline: {e}")
        return None, None

# =============================================
# 3. ROUTE APLIKASI WEB (FLASK)
# =============================================

@app.route('/')
def index():
    return render_template('index.html')


# ✏️ --- PERUBAHAN 2: Modifikasi route `/predict` ---
@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return redirect(url_for('index'))
    file = request.files['video']
    if file.filename == '':
        return redirect(url_for('index'))
    
    if file:
        filename = secure_filename(file.filename)
        temp_video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(temp_video_path)
        
        print(f"🚀 Memulai prediksi untuk: {filename}")
        
        # ✏️ Tangkap DUA nilai dari `run_system_prediction`
        hasil_prediksi, confidence_score = run_system_prediction(
            temp_video_path, DETECTOR, SCALER, MODEL_JST
        )
        
        os.remove(temp_video_path)
        print("🚀 Prediksi Selesai. File sementara dihapus.")
        
        # Logika untuk menerjemahkan hasil
        if hasil_prediksi == 1:
            hasil_teks = "BUATAN AI"
            hasil_class = "ai"
            persentase_teks = f"{confidence_score * 100:.2f}%" # Format persentase
        elif hasil_prediksi == 0:
            hasil_teks = "BUKAN BUATAN AI (ASLI)"
            hasil_class = "asli"
            persentase_teks = f"{confidence_score * 100:.2f}%" # Format persentase
        else:
            hasil_teks = "TIDAK DAPAT MEMPREDIKSI"
            hasil_class = "error"
            persentase_teks = "N/A" # Tidak ada persentase jika error
            
        # ✏️ Kirim `persentase` ke template
        return render_template('result.html', 
                               hasil=hasil_teks, 
                               video_nama=filename, 
                               css_class=hasil_class,
                               persentase=persentase_teks) # <-- Variabel baru

# =============================================
# 4. JALANKAN APLIKASI
# =============================================
if __name__ == "__main__":
    app.run(debug=True)