
from torch.utils.data import DataLoader

from src.dataset.voice_dataset import VoiceDataset
from src.dataset.collate import collate_fn


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

DEFAULT_BATCH_SIZE = 4
DEFAULT_NUM_WORKERS = 2


# ============================================================
# CREATE ONE DATALOADER
# ============================================================

def create_dataloader(
    split="train",
    batch_size=DEFAULT_BATCH_SIZE,
    num_workers=DEFAULT_NUM_WORKERS,
    shuffle=None,
    pin_memory=True,
    drop_last=None,
    validate_cache=True,
):
    """
    Membuat DataLoader untuk satu split.

    Args:
        split:
            train, dev, atau test.

        batch_size:
            Jumlah audio dalam satu batch.

        num_workers:
            Jumlah subprocess untuk loading data.

        shuffle:
            Mengacak data. Default True untuk train.

        pin_memory:
            Mempercepat transfer tensor ke GPU CUDA.

        drop_last:
            Membuang batch terakhir jika ukurannya
            kurang dari batch_size.

        validate_cache:
            Memeriksa cache sebelum membuat DataLoader.

    Returns:
        DataLoader
    """

    if split not in ("train", "dev", "test"):
        raise ValueError(
            f"Invalid split: {split}. "
            "Choose train, dev, or test."
        )

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    # --------------------------------------------------------
    # Split-specific configuration
    # --------------------------------------------------------

    if shuffle is None:
        shuffle = split == "train"

    if drop_last is None:
        drop_last = split == "train"

    # --------------------------------------------------------
    # Initialize dataset
    # --------------------------------------------------------

    dataset = VoiceDataset(
        split=split,
        validate=validate_cache,
    )

    # --------------------------------------------------------
    # Initialize DataLoader
    # --------------------------------------------------------

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=collate_fn,
        persistent_workers=(num_workers > 0),
    )

    print("\n" + "=" * 60)
    print("DATALOADER CREATED")
    print("=" * 60)
    print(f"Split          : {split}")
    print(f"Dataset size   : {len(dataset)}")
    print(f"Batch size     : {batch_size}")
    print(f"Num workers    : {num_workers}")
    print(f"Shuffle        : {shuffle}")
    print(f"Drop last      : {drop_last}")
    print(f"Pin memory     : {pin_memory}")
    print(f"Total batches  : {len(loader)}")
    print("=" * 60)

    return loader


# ============================================================
# CREATE ALL DATALOADERS
# ============================================================

def create_all_dataloaders(
    batch_size=DEFAULT_BATCH_SIZE,
    num_workers=DEFAULT_NUM_WORKERS,
    pin_memory=True,
    validate_cache=True,
):
    """
    Membuat DataLoader train, dev, dan test.

    Returns:
        {
            "train": train_loader,
            "dev": dev_loader,
            "test": test_loader
        }
    """

    loaders = {}

    for split in ("train", "dev", "test"):

        loaders[split] = create_dataloader(
            split=split,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            validate_cache=validate_cache,
        )

    return loaders
