import os, cv2

# Path LOKAL
folder_buatan = "./1_data_input/BUATAN AI"
folder_non_ai = "./1_data_input/BUKAN BUATAN AI"

root_output = "./2_hasil_frame"
os.makedirs(root_output, exist_ok=True)

output_buatan = os.path.join(root_output, "BUATAN_AI")
output_non_ai = os.path.join(root_output, "BUKAN_BUATAN_AI")

os.makedirs(output_buatan, exist_ok=True)
os.makedirs(output_non_ai, exist_ok=True)

def extract_3_frames(video_folder, output_folder):
    videos = [v for v in os.listdir(video_folder) if v.lower().endswith('.mp4')]
    print(f"🎥 {len(videos)} video ditemukan di {video_folder}\n")

    for i, vid in enumerate(videos, start=1):
        video_path = os.path.join(video_folder, vid)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"❌ Tidak bisa membuka {vid}")
            continue

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < 3:
            print(f"⚠️ {vid} terlalu pendek ({total} frame), dilewati")
            continue

        positions = [0, total // 2, total - 2]
        video_dir = os.path.join(output_folder, f"video_{i}")
        os.makedirs(video_dir, exist_ok=True)
        print(f"▶️ Ekstraksi {vid} → {video_dir}")

        for j, pos in enumerate(positions):
            cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
            ret, frame = cap.read()
            if ret:
                frame_path = os.path.join(video_dir, f"frame_{j+1}.jpg")
                cv2.imwrite(frame_path, frame)
                print(f"   💾 Simpan {frame_path}")
        cap.release()

if __name__ == "__main__":
    print("🚀 Mulai ekstraksi ke folder '2_hasil_frame' ...\n")
    extract_3_frames(folder_buatan, output_buatan)
    extract_3_frames(folder_non_ai, output_non_ai)
    print("\n🎉 Selesai! Semua hasil ada di folder '2_hasil_frame'")