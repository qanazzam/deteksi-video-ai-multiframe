import os, cv2, numpy as np, pandas as pd
from skimage.feature import hog, graycomatrix, graycoprops

# Path LOKAL
input_root = "./4_hasil_segmentasi"
output_csv = "./5_hasil_fitur/fitur_HOG_GLCM_DARI_SEGMENTASI.csv"
os.makedirs("./5_hasil_fitur", exist_ok=True)
categories = ["BUATAN_AI", "BUKAN_BUATAN_AI"]

def extract_features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # HOG
    hog_feat, _ = hog(gray, orientations=9, pixels_per_cell=(16,16),
                      cells_per_block=(2,2), block_norm='L2-Hys',
                      visualize=True, feature_vector=True)
    hog_mean = hog_feat.mean()
    hog_std  = hog_feat.std()

    # GLCM
    glcm = graycomatrix(gray, distances=[1], angles=[0],
                        levels=256, symmetric=True, normed=True)
    contrast    = graycoprops(glcm, 'contrast')[0,0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0,0]
    energy      = graycoprops(glcm, 'energy')[0,0]
    correlation = graycoprops(glcm, 'correlation')[0,0]

    return [hog_mean, hog_std, contrast, homogeneity, energy, correlation]

if __name__ == "__main__":
    data = []
    for cat in categories:
        cat_path = os.path.join(input_root, cat)
        if not os.path.exists(cat_path): continue
        print(f"Memproses folder: {cat_path}")
        for folder in sorted(os.listdir(cat_path)):
            folder_path = os.path.join(cat_path, folder)
            if not os.path.isdir(folder_path): continue
            for file in sorted(os.listdir(folder_path)):
                if not file.lower().endswith((".jpg",".png",".jpeg")): continue
                path = os.path.join(folder_path, file)
                img = cv2.imread(path)
                if img is None: continue
                feats = extract_features(img)
                data.append([cat, folder, file] + feats)

    columns = ["Kategori","Folder","File",
               "HOG_mean","HOG_std",
               "Contrast","Homogeneity","Energy","Correlation"]
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(output_csv, index=False)
    print("✅ Berhasil disimpan di:", output_csv)