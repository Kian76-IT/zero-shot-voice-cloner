import json
import shutil
from pathlib import Path

manifest_path = Path("datasets/metadata/test_manifest.json")
audio_root = Path("datasets/raw/libritts/train-clean-100")
output_dir = Path("inference")

with open(manifest_path, "r", encoding="utf-8") as f:
    data = json.load(f)


def resolve_audio_path(wav_path):
    normalized = wav_path.replace("\\", "/")
    parts = Path(normalized).parts

    index = parts.index("train-clean-100")
    return audio_root / Path(*parts[index + 1:])


source = None

for item in data:
    path = resolve_audio_path(item["wav_path"])

    if item["duration"] >= 5 and path.exists():
        source = (item, path)
        break

if source is None:
    raise FileNotFoundError("Source audio tidak ditemukan.")

source_item, source_path = source

target = None

for item in data:
    path = resolve_audio_path(item["wav_path"])

    if (
        item["speaker_id"] != source_item["speaker_id"]
        and 5 <= item["duration"] <= 12
        and path.exists()
    ):
        target = (item, path)
        break

if target is None:
    raise FileNotFoundError("Target reference tidak ditemukan.")

target_item, target_path = target

output_dir.mkdir(parents=True, exist_ok=True)

shutil.copy2(source_path, output_dir / "source.wav")
shutil.copy2(target_path, output_dir / "target_reference.wav")

print("=" * 50)
print("INFERENCE AUDIO BERHASIL DISIAPKAN")
print("=" * 50)

print("\nSOURCE")
print("Speaker ID:", source_item["speaker_id"])
print("Duration:", source_item["duration"])
print("Text:", source_item["text"])
print("File:", output_dir / "source.wav")

print("\nTARGET REFERENCE")
print("Speaker ID:", target_item["speaker_id"])
print("Duration:", target_item["duration"])
print("Text:", target_item["text"])
print("File:", output_dir / "target_reference.wav")

print("\nSpeaker berbeda:",
      source_item["speaker_id"] != target_item["speaker_id"])
