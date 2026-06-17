import os, cv2, numpy as np, re, shutil
from mtcnn.mtcnn import MTCNN

# Path LOKAL
input_root_pre = "./3_hasil_preprocessing"
output_root_seg = "./4_hasil_segmentasi"
os.makedirs(output_root_seg, exist_ok=True)
categories = ["BUATAN_AI", "BUKAN_BUATAN_AI"]

TARGET = 256
MIN_CONF = 0.90
MARGIN   = 0.20

# Fungsi helper (sama persis)
def safe_crop(img, x, y, w, h, margin_ratio=0.1):
    H, W = img.shape[:2]
    mx = int(w * margin_ratio); my = int(h * margin_ratio)
    x0 = max(0, x - mx); y0 = max(0, y - my)
    x1 = min(W, x + w + mx); y1 = min(H, y + h + my)
    return img[y0:y1, x0:x1]

def center_crop_square(img, target=256):
    H, W = img.shape[:2]
    side = min(H, W)
    y0 = max(0, (H - side)//2); x0 = max(0, (W - side)//2)
    roi = img[y0:y0+side, x0:x0+side]
    if side != target:
        roi = cv2.resize(roi, (target, target), interpolation=cv2.INTER_AREA)
    return roi

def mtcnn_face_crop(detector, img_bgr, target=256, min_conf=0.9, margin_ratio=0.1):
    if img_bgr is None or img_bgr.size == 0: return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    dets = detector.detect_faces(img_rgb)
    if not dets: return None
    best = None; best_area = 0
    for d in dets:
        conf = d.get('confidence', 0.0)
        if conf < min_conf: continue
        x, y, w, h = d['box']
        area = max(0, w) * max(0, h)
        if area > best_area:
            best = (x, y, w, h); best_area = area
    if best is None: return None
    x, y, w, h = best
    face = safe_crop(img_bgr, x, y, w, h, margin_ratio=margin_ratio)
    face_sq = center_crop_square(face, target=target)
    return face_sq

def read_best_source_frame(folder_path, j):
    cand = [f"prep_{j}_original.jpg", f"prep_{j}_resize.jpg", f"prep_{j}_normalize.jpg"]
    for fname in cand:
        fpath = os.path.join(folder_path, fname)
        if os.path.exists(fpath):
            img = cv2.imread(fpath)
            if img is not None: return img, fname
    return None, None

# Proses utama
if __name__ == "__main__":
    detector = MTCNN() # Inisialisasi MTCNN
    if os.path.exists(output_root_seg): shutil.rmtree(output_root_seg)
    os.makedirs(output_root_seg, exist_ok=True)
    
    for category in categories:
        in_cat = os.path.join(input_root_pre, category)
        out_cat = os.path.join(output_root_seg, category)
        os.makedirs(out_cat, exist_ok=True)
        videos = sorted([v for v in os.listdir(in_cat) if os.path.isdir(os.path.join(in_cat, v))])
        print(f"\n📂 Kategori {category}: {len(videos)} folder video")

        for vid in videos:
            in_vid  = os.path.join(in_cat, vid)
            out_vid = os.path.join(out_cat, f"seg_{vid.replace('preprocessing_', '')}")
            os.makedirs(out_vid, exist_ok=True)
            total_saved = 0
            for j in (1, 2, 3):
                img, used_src = read_best_source_frame(in_vid, j)
                if img is None: continue
                face_roi = mtcnn_face_crop(detector, img, target=TARGET, min_conf=MIN_CONF, margin_ratio=MARGIN)
                if face_roi is not None:
                    out_path = os.path.join(out_vid, f"seg_{j}_mtcnn.jpg")
                    cv2.imwrite(out_path, face_roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    total_saved += 1
                else:
                    center_roi = center_crop_square(img, target=TARGET)
                    out_path = os.path.join(out_vid, f"seg_{j}_center.jpg")
                    cv2.imwrite(out_path, center_roi, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    total_saved += 1
            print(f"✅ {vid}: {total_saved} file segmentasi disimpan")
    print("\n🎯 Selesai. Hasil ada di:", output_root_seg)