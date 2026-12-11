
from pathlib import Path

import numpy as np
import torch

from src.preprocessing.hubert import HubertContentExtractor


# Project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Sample WAV file.
TEST_AUDIO = (
    PROJECT_ROOT
    / "datasets/raw/libritts/train-clean-100"
    / "2911/15045/2911_15045_000006_000000.wav"
)

# Temporary output.
OUTPUT_DIR = PROJECT_ROOT / "outputs/preprocessing"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "hubert_sample.npy"


def main():

    print("=" * 60)
    print("HUBERT CONTENT EXTRACTION TEST")
    print("=" * 60)

    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Initialize HuBERT.
    extractor = HubertContentExtractor(
        model_name="facebook/hubert-base-ls960",
        layer=9,
    )

    print("\nExtracting features...")

    # Extract content features.
    features = extractor.extract_from_file(TEST_AUDIO)

    # Display results.
    print("\n" + "=" * 60)
    print("EXTRACTION RESULTS")
    print("=" * 60)

    print(f"Audio path   : {TEST_AUDIO}")
    print(f"Feature shape: {features.shape}")
    print(f"Feature dtype: {features.dtype}")
    print(f"Feature min  : {features.min():.6f}")
    print(f"Feature max  : {features.max():.6f}")
    print(f"Feature mean : {features.mean():.6f}")
    print(f"Feature std  : {features.std():.6f}")
    print(f"Finite values: {np.isfinite(features).all()}")

    # Save temporary sample.
    np.save(OUTPUT_FILE, features)

    print(f"\nSaved to: {OUTPUT_FILE}")
    print("\nHuBERT extraction test completed successfully.")


if __name__ == "__main__":
    main()
