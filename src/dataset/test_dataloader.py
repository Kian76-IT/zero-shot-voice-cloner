
import torch

from src.dataset.dataloader import create_all_dataloaders


# ============================================================
# CREATE ALL DATALOADERS
# ============================================================

loaders = create_all_dataloaders(
    batch_size=4,
    num_workers=2,
    pin_memory=torch.cuda.is_available(),
    validate_cache=True,
)


# ============================================================
# TEST EACH SPLIT
# ============================================================

print("\n" + "=" * 60)
print("DATALOADER TEST")
print("=" * 60)

for split, loader in loaders.items():

    print(f"\nTesting split: {split}")

    batch = next(iter(loader))

    print("Content :", tuple(batch["content"].shape))
    print("Mel     :", tuple(batch["mel"].shape))
    print("F0      :", tuple(batch["f0"].shape))
    print("Speaker :", tuple(batch["speaker"].shape))
    print("Lengths :", tuple(batch["lengths"].shape))
    print("Mask    :", tuple(batch["mask"].shape))

    # Validate batch dimensions
    batch_size = batch["content"].shape[0]
    max_frames = batch["content"].shape[1]

    assert batch["content"].shape == (
        batch_size, max_frames, 768
    )

    assert batch["mel"].shape == (
        batch_size, 80, max_frames
    )

    assert batch["f0"].shape == (
        batch_size, max_frames, 2
    )

    assert batch["speaker"].shape == (
        batch_size, 512
    )

    assert torch.equal(
        batch["mask"].sum(dim=1),
        batch["lengths"],
    )

    assert batch_size == 4

    print(f"Batch size: {batch_size}")
    print("Validation: PASSED")


# ============================================================
# FINAL RESULT
# ============================================================

print("\n" + "=" * 60)
print("ALL DATALOADER TESTS PASSED")
print("=" * 60)
