import json
from pathlib import Path
from collections import Counter

MANIFEST = (
    Path.home()
    / "voice_conversion"
    / "datasets"
    / "metadata"
    / "train-clean-100_limit12000_min4.0_maxNone_seed0_dur1.json"
)

MIN_UTTERANCES = 10
MAX_UTTERANCES = 100

with open(MANIFEST, "r", encoding="utf-8") as f:
    data = json.load(f)

speaker_counts = Counter(
    item["speaker_id"] for item in data
)

# Pilih speaker yang memenuhi kriteria
selected_speakers = {
    speaker
    for speaker, count in speaker_counts.items()
    if MIN_UTTERANCES <= count <= MAX_UTTERANCES
}

filtered_data = [
    item for item in data
    if item["speaker_id"] in selected_speakers
]

print("=== FILTERING RESULTS ===")
print(f"Original utterances : {len(data)}")
print(f"Original speakers   : {len(speaker_counts)}")
print()
print(f"Selected speakers   : {len(selected_speakers)}")
print(f"Filtered utterances : {len(filtered_data)}")
print(
    f"Filtered duration   : "
    f"{sum(x['duration'] for x in filtered_data) / 3600:.2f} hours"
)

print()
print("=== SPEAKER DISTRIBUTION AFTER FILTERING ===")

filtered_counts = Counter(
    item["speaker_id"] for item in filtered_data
)

print(f"Minimum : {min(filtered_counts.values())}")
print(f"Maximum : {max(filtered_counts.values())}")
print(f"Average : {len(filtered_data) / len(filtered_counts):.2f}")