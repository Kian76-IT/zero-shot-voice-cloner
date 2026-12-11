
import torch
from torch.utils.data import DataLoader

from src.dataset.voice_dataset import VoiceDataset
from src.dataset.collate import collate_fn


# Load training dataset
dataset = VoiceDataset(
    split="train",
    validate=False,
)

# Create DataLoader for testing collate
loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn,
)

# Get one batch
batch = next(iter(loader))

print("=" * 60)
print("COLLATE FUNCTION TEST")
print("=" * 60)

for key, value in batch.items():

    if isinstance(value, torch.Tensor):
        print(
            f"{key:12s} | "
            f"shape={tuple(value.shape)} | "
            f"dtype={value.dtype}"
        )
    else:
        print(f"{key:12s} | {value}")

# Validate dimensions
B = 4
T = batch["lengths"].max().item()

assert batch["content"].shape == (B, T, 768)
assert batch["mel"].shape == (B, 80, T)
assert batch["f0"].shape == (B, T, 2)
assert batch["speaker"].shape == (B, 512)
assert batch["lengths"].shape == (B,)
assert batch["mask"].shape == (B, T)

# Check valid frame counts
assert torch.equal(
    batch["mask"].sum(dim=1),
    batch["lengths"],
)

# Check finite values
for key in ["content", "mel", "f0", "speaker"]:
    assert torch.isfinite(batch[key]).all(), (
        f"Non-finite values in {key}"
    )

print("=" * 60)
print("Collate function test completed successfully.")
print("=" * 60)
