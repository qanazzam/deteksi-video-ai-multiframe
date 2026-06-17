import os

# Path LOKAL (bukan Google Drive)
folder_buatan = './1_data_input/BUATAN AI'
folder_non_ai = './1_data_input/BUKAN BUATAN AI'

def rename_videos(folder_path, prefix):
    files = sorted(os.listdir(folder_path))
    count = 1
    for file in files:
        if file.lower().endswith('.mp4'):
            old_path = os.path.join(folder_path, file)
            new_name = f"{prefix}_{count}.mp4"
            new_path = os.path.join(folder_path, new_name)
            os.rename(old_path, new_path)
            print(f"✅ {file} → {new_name}")
            count += 1

# Ini membuat skrip bisa dijalankan dari terminal
if __name__ == "__main__":
    print("🚀 Rename di folder BUATAN AI...")
    rename_videos(folder_buatan, "BUATAN_AI")

    print("\n🚀 Rename di folder BUKAN BUATAN AI...")
    rename_videos(folder_non_ai, "BUKAN_BUATAN_AI")

    print("\n🎉 Semua file berhasil di-rename!")