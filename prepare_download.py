import json
from pathlib import Path

BASE_DIR = Path.home() / "voice_conversion"
METADATA_DIR = BASE_DIR / "datasets" / "metadata"

SPLITS = ["train", "dev", "test"]

# Prefix path pada manifest Google Drive
PREFIX = "datasets\\libritts\\train-clean-100\\"

download_files = set()

for split in SPLITS:
    manifest_path = METADATA_DIR / f"{split}_manifest.json"

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for item in data:
        wav_path = item["wav_path"]

        # Hilangkan prefix dataset
        if not wav_path.startswith(PREFIX):
            raise ValueError(f"Unexpected path: {wav_path}")

        relative_path = wav_path[len(PREFIX):]

        # Ubah Windows separator menjadi Linux separator
        relative_path = relative_path.replace("\\", "/")

        download_files.add(relative_path)

# Simpan daftar file untuk Rclone
output_path = METADATA_DIR / "audio_download_list.txt"

with open(output_path, "w", encoding="utf-8") as f:
    for path in sorted(download_files):
        f.write(path + "\n")

print("=== DOWNLOAD LIST ===")
print(f"Total audio files : {len(download_files)}")
print(f"Output            : {output_path}")