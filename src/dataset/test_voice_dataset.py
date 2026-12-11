
from src.dataset.voice_dataset import VoiceDataset


dataset = VoiceDataset(
    split="train",
    validate=True,
)

print("\n" + "=" * 60)
print("VOICE DATASET TEST")
print("=" * 60)

print("Dataset length:", len(dataset))

sample = dataset[0]

for key, value in sample.items():

    if hasattr(value, "shape"):
        print(
            f"{key:12s} | "
            f"shape={tuple(value.shape)} | "
            f"dtype={value.dtype}"
        )
    else:
        print(f"{key:12s} | {value}")

print("=" * 60)
print("VoiceDataset test completed successfully.")
