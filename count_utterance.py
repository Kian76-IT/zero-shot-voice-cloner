import json
from pathlib import Path
from collections import Counter

path = (
    Path.home()
    / "voice_conversion"
    / "datasets"
    / "metadata"
    / "train-clean-100_limit12000_min4.0_maxNone_seed0_dur1.json"
)

with open(path, "r", encoding="utf-8") as f:
    data = json.load(f)

# Statistik speaker
speaker_counts = Counter(
    item["speaker_id"] for item in data
)

# Statistik durasi
durations = [item["duration"] for item in data]

print("\n=== DATASET SUMMARY ===")
print(f"Total utterances : {len(data)}")
print(f"Total speakers   : {len(speaker_counts)}")
print(f"Total duration   : {sum(durations) / 3600:.2f} hours")
print(f"Minimum duration : {min(durations):.2f} seconds")
print(f"Maximum duration : {max(durations):.2f} seconds")

print("\n=== SPEAKER DISTRIBUTION ===")
print(f"Minimum audio/speaker : {min(speaker_counts.values())}")
print(f"Maximum audio/speaker : {max(speaker_counts.values())}")
print(f"Average audio/speaker : {len(data) / len(speaker_counts):.2f}")

print("\nTop 10 speakers:")
for speaker, count in speaker_counts.most_common(10):
    print(f"Speaker {speaker}: {count} utterances")

print("\nBottom 10 speakers:")
for speaker, count in speaker_counts.most_common()[-10:]:
    print(f"Speaker {speaker}: {count} utterances")