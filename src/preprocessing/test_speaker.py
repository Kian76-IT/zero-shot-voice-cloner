from pathlib import Path

import numpy as np

from src.preprocessing.audio import load_audio
from src.preprocessing.speaker import XTTSpeakerEncoder


def main():
    print("=" * 60)
    print("XTTS SPEAKER EMBEDDING TEST")
    print("=" * 60)

    # Gunakan audio yang sama dengan pengujian preprocessing sebelumnya.
    audio_path = Path(
        "datasets/raw/libritts/train-clean-100/"
        "2911/15045/2911_15045_000006_000000.wav"
    )

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio tidak ditemukan: {audio_path}")

    # Load dan preprocess audio.
    waveform, sample_rate = load_audio(str(audio_path))

    print("\nAudio loaded successfully.")
    print(f"Audio path  : {audio_path.resolve()}")
    print(f"Sample rate : {sample_rate}")
    print(f"Duration    : {len(waveform) / sample_rate:.4f} seconds")

    # Load XTTS-v2.
    print("\nLoading speaker encoder...")
    encoder = XTTSpeakerEncoder()

    # Extract embedding.
    print("\nExtracting speaker embedding...")
    embedding = encoder.extract(
        waveform=waveform,
        sample_rate=sample_rate,
    )

    print("\n" + "=" * 60)
    print("EXTRACTION RESULTS")
    print("=" * 60)

    print(f"Embedding shape : {embedding.shape}")
    print(f"Embedding dtype : {embedding.dtype}")
    print(f"Minimum         : {embedding.min():.6f}")
    print(f"Maximum         : {embedding.max():.6f}")
    print(f"Mean            : {embedding.mean():.6f}")
    print(f"Std             : {embedding.std():.6f}")
    print(f"Finite values   : {np.isfinite(embedding).all()}")

    # Simpan hasil pengujian.
    output_dir = Path("outputs/preprocessing")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "speaker_sample.npy"
    np.save(output_path, embedding)

    print(f"\nSaved to: {output_path.resolve()}")

    # Validasi.
    assert embedding.shape == (512,)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()

    print("\nSpeaker embedding extraction test completed successfully.")


if __name__ == "__main__":
    main()
