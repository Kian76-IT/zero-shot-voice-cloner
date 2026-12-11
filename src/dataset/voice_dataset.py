
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_DIR = PROJECT_ROOT / "datasets" / "metadata"
CACHE_ROOT = PROJECT_ROOT / "datasets" / "cache_speechbrain"


# ============================================================
# MANIFEST CONFIGURATION
# ============================================================

SPLIT_MANIFESTS = {
    "train": "train_manifest.json",
    "dev": "dev_manifest.json",
    "test": "test_manifest.json",
}


# ============================================================
# VOICE DATASET
# ============================================================

class VoiceDataset(Dataset):

    def __init__(
        self,
        split="train",
        manifest_path=None,
        cache_root=CACHE_ROOT,
        validate=True,
    ):
        """
        PyTorch Dataset untuk Zero-Shot Voice Conversion.

        Args:
            split:
                train, dev, atau test.

            manifest_path:
                Path manifest custom (opsional).

            cache_root:
                Lokasi cache preprocessing.

            validate:
                Memeriksa keberadaan dan struktur cache.
        """

        if split not in SPLIT_MANIFESTS:
            raise ValueError(
                f"Invalid split: {split}. "
                f"Choose from {list(SPLIT_MANIFESTS.keys())}"
            )

        self.split = split
        self.cache_root = Path(cache_root)
        self.validate = validate

        # ----------------------------------------------------
        # Load manifest
        # ----------------------------------------------------

        if manifest_path is None:
            manifest_path = (
                MANIFEST_DIR / SPLIT_MANIFESTS[split]
            )

        self.manifest_path = Path(manifest_path)

        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Manifest not found: {self.manifest_path}"
            )

        import json

        with open(self.manifest_path, "r", encoding="utf-8") as file:
            self.records = json.load(file)

        if not isinstance(self.records, list):
            raise ValueError("Manifest must contain a list.")

        if len(self.records) == 0:
            raise ValueError(
                f"Manifest is empty: {self.manifest_path}"
            )

        print("=" * 60)
        print("VOICE DATASET INITIALIZED")
        print("=" * 60)
        print(f"Split         : {self.split}")
        print(f"Manifest      : {self.manifest_path}")
        print(f"Cache root    : {self.cache_root}")
        print(f"Total records : {len(self.records)}")

        if self.validate:
            self._validate_cache_files()

    # ========================================================
    # CACHE PATH
    # ========================================================

    def get_cache_path(self, record):
        """
        Membentuk path cache berdasarkan struktur:

        cache_new/
            train/
                speaker_id/
                    chapter_id/
                        utt_id.npz
        """

        speaker_id = str(record["speaker_id"])
        chapter_id = str(record["chapter_id"])
        utt_id = str(record["utt_id"])

        return (
            self.cache_root
            / self.split
            / speaker_id
            / chapter_id
            / f"{utt_id}.npz"
        )

    # ========================================================
    # CACHE VALIDATION
    # ========================================================

    def _validate_cache_files(self):

        required_keys = {
            "content",
            "mel",
            "f0",
            "speaker",
            "utt_id",
            "speaker_id",
        }

        missing = []

        for record in self.records:

            cache_path = self.get_cache_path(record)

            if not cache_path.exists():
                missing.append(str(cache_path))
                continue

            try:
                with np.load(cache_path, allow_pickle=False) as data:

                    if not required_keys.issubset(data.files):
                        missing.append(str(cache_path))
                        continue

            except Exception:
                missing.append(str(cache_path))

        if missing:
            raise RuntimeError(
                f"Found {len(missing)} missing or invalid cache files. "
                f"Example: {missing[:3]}"
            )

        print("Cache validation: PASSED")
        print("=" * 60)

    # ========================================================
    # DATASET LENGTH
    # ========================================================

    def __len__(self):
        return len(self.records)

    # ========================================================
    # LOAD ONE SAMPLE
    # ========================================================

    def __getitem__(self, index):

        record = self.records[index]

        cache_path = self.get_cache_path(record)

        if not cache_path.exists():
            raise FileNotFoundError(
                f"Cache not found: {cache_path}"
            )

        # ----------------------------------------------------
        # Load NPZ
        # ----------------------------------------------------

        with np.load(cache_path, allow_pickle=False) as data:

            content = np.asarray(
                data["content"],
                dtype=np.float32,
            )

            mel = np.asarray(
                data["mel"],
                dtype=np.float32,
            )

            f0 = np.asarray(
                data["f0"],
                dtype=np.float32,
            )

            speaker = np.asarray(
                data["speaker"],
                dtype=np.float32,
            )

            utt_id = str(data["utt_id"].item())
            speaker_id = str(data["speaker_id"].item())

        # ----------------------------------------------------
        # Shape validation
        # ----------------------------------------------------

        if content.ndim != 2 or content.shape[1] != 768:
            raise ValueError(
                f"Invalid content shape: {content.shape}"
            )

        if mel.ndim != 2 or mel.shape[0] != 80:
            raise ValueError(
                f"Invalid mel shape: {mel.shape}"
            )

        if f0.ndim != 2 or f0.shape[1] != 2:
            raise ValueError(
                f"Invalid F0 shape: {f0.shape}"
            )

        if speaker.shape != (512,):
            raise ValueError(
                f"Invalid speaker shape: {speaker.shape}"
            )

        # Semua fitur temporal harus memiliki frame yang sama.
        frames = mel.shape[1]

        if content.shape[0] != frames:
            raise ValueError("Content and mel frame mismatch.")

        if f0.shape[0] != frames:
            raise ValueError("F0 and mel frame mismatch.")

        # ----------------------------------------------------
        # Numerical validation
        # ----------------------------------------------------

        for name, feature in [
            ("content", content),
            ("mel", mel),
            ("f0", f0),
            ("speaker", speaker),
        ]:

            if not np.isfinite(feature).all():
                raise ValueError(
                    f"Non-finite values found in {name}: {utt_id}"
                )

        # ----------------------------------------------------
        # Convert NumPy -> PyTorch Tensor
        # ----------------------------------------------------

        sample = {
            "content": torch.from_numpy(
                np.ascontiguousarray(content)
            ),

            "mel": torch.from_numpy(
                np.ascontiguousarray(mel)
            ),

            "f0": torch.from_numpy(
                np.ascontiguousarray(f0)
            ),

            "speaker": torch.from_numpy(
                np.ascontiguousarray(speaker)
            ),

            "length": torch.tensor(
                frames,
                dtype=torch.long,
            ),

            "utt_id": utt_id,
            "speaker_id": speaker_id,
        }

        return sample