import os, cv2, numpy as np, shutil
from math import floor
np.random.seed(0)

input_root  = "./2_hasil_frame"
output_root = "./3_hasil_preprocessing"
os.makedirs(output_root, exist_ok=True)
categories = ["BUATAN_AI", "BUKAN_BUATAN_AI"]

def resize_keep_aspect_center_crop(img, target=256):
    h, w = img.shape[:2]
    s = target / min(h, w)
    img2 = cv2.resize(img, (int(w*s), int(h*s)), interpolation=cv2.INTER_AREA)
    h2, w2 = img2.shape[:2]
    y0 = max(0, (h2 - target)//2); x0 = max(0, (w2 - target)//2)
    return img2[y0:y0+target, x0:x0+target]

def normalize_minmax(img):
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = cv2.normalize(img[..., c], None, 0, 255, cv2.NORM_MINMAX)
    return out

TRANSFORMS = {
    "original": lambda x: x,
    "resize":   lambda x: resize_keep_aspect_center_crop(x, 256),
    "normalize": lambda x: normalize_minmax(resize_keep_aspect_center_crop(x, 256)),
}

def pick_three_indices(n):
    if n <= 0: return []
    if n == 1: return [0]
    if n == 2: return [0, 1]
    a = 0; b = n//2; c = n-1
    return sorted(set([a, b, c]))

if __name__ == "__main__":
    for category in categories:
        in_cat  = os.path.join(input_root, category)
        out_cat = os.path.join(output_root, category)
        if os.path.exists(out_cat): shutil.rmtree(out_cat)
        os.makedirs(out_cat, exist_ok=True)
        videos = sorted([v for v in os.listdir(in_cat) if os.path.isdir(os.path.join(in_cat, v))])
        print(f"\n📂 Kategori {category}: {len(videos)} folder video")

        for video in videos:
            video_path  = os.path.join(in_cat, video)
            out_video   = os.path.join(out_cat, f"preprocessing_{video}")
            os.makedirs(out_video, exist_ok=True)
            frames = sorted([f for f in os.listdir(video_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            if not frames: continue
            idxs = pick_three_indices(len(frames))
            total_saved = 0
            for j, i in enumerate(idxs, start=1):
                img = cv2.imread(os.path.join(video_path, frames[i]))
                if img is None: continue
                for name, fn in TRANSFORMS.items():
                    out_img = fn(img)
                    out_name = f"prep_{j}_{name}.jpg"
                    cv2.imwrite(os.path.join(out_video, out_name), out_img)
                    total_saved += 1
            print(f"✅ {video}: {total_saved} file tersimpan")
    print("\n🎯 Selesai. Output di:", output_root)