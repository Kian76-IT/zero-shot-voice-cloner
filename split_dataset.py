import json
import random
from pathlib import Path
from collections import Counter

# Configuration
SEED = 42

BASE_DIR = Path.home() / "voice_conversion"

INPUT_PATH = (
    BASE_DIR
    / "datasets"
    / "metadata"
    / "train-clean-100_limit12000_min4.0_maxNone_seed0_dur1.json"
)

OUTPUT_DIR = BASE_DIR / "datasets" / "metadata"

MIN_UTTERANCES = 10
MAX_UTTERANCES = 100

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

# Load manifest
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

# Filter speakers
speaker_counts = Counter(
    item["speaker_id"] for item in data
)

selected_speakers = {
    speaker
    for speaker, count in speaker_counts.items()
    if MIN_UTTERANCES <= count <= MAX_UTTERANCES
}

filtered_data = [
    item for item in data
    if item["speaker_id"] in selected_speakers
]

# Split speakers
speakers = sorted(selected_speakers)

random.seed(SEED)
random.shuffle(speakers)

n = len(speakers)

train_end = int(n * TRAIN_RATIO)
val_end = train_end + int(n * VAL_RATIO)

train_speakers = set(speakers[:train_end])
val_speakers = set(speakers[train_end:val_end])
test_speakers = set(speakers[val_end:])

# Split utterances
splits = {
    "train": [],
    "dev": [],
    "test": []
}

for item in filtered_data:
    speaker = item["speaker_id"]

    if speaker in train_speakers:
        splits["train"].append(item)
    elif speaker in val_speakers:
        splits["dev"].append(item)
    else:
        splits["test"].append(item)

# Save manifests
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for name, items in splits.items():
    output_path = OUTPUT_DIR / f"{name}_manifest.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"{name.upper()}:")
    print(f"  Speakers   : {len(set(x['speaker_id'] for x in items))}")
    print(f"  Utterances : {len(items)}")
    print(f"  Duration   : {sum(x['duration'] for x in items) / 3600:.2f} hours")

# Verify no speaker overlap
assert train_speakers.isdisjoint(val_speakers)
assert train_speakers.isdisjoint(test_speakers)
assert val_speakers.isdisjoint(test_speakers)

print("\nSpeaker overlap check: PASSED")
print("Manifest files saved:", OUTPUT_DIR)