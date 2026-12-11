from pathlib import Path

import numpy as np

from src.preprocessing.audio import load_audio
from src.preprocessing.mel import extract_mel


# ======================================================
# PROJECT CONFIGURATION
# ======================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_AUDIO = (
    PROJECT_ROOT
    / "datasets/raw/libritts/train-clean-100"
    / "2911/15045/2911_15045_000006_000000.wav"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs/preprocessing"
OUTPUT_PATH = OUTPUT_DIR / "mel_sample.npy"


# ======================================================
# MEL CONFIGURATION
# ======================================================

SAMPLE_RATE = 22050
N_FFT = 1024
WIN_LENGTH = 1024
HOP_LENGTH = 256
N_MELS = 80
F_MIN = 0.0
F_MAX = 8000.0


# ======================================================
# MAIN TEST
# ======================================================

def main():

    print("=" * 60)
    print("MEL SPECTROGRAM EXTRACTION TEST")
    print("=" * 60)

    # --------------------------------------------------
    # 1. Load dan preprocess audio
    # --------------------------------------------------
    waveform, sample_rate = load_audio(
        audio_path=TEST_AUDIO,
        target_sample_rate=SAMPLE_RATE,
        expected_input_sample_rate=24000,
    )

    print("\nAudio loaded successfully.")
    print(f"Audio path   : {TEST_AUDIO}")
    print(f"Sample rate  : {sample_rate}")
    print(f"Duration     : {len(waveform) / sample_rate:.4f} seconds")

    # --------------------------------------------------
    # 2. Extract mel spectrogram
    # --------------------------------------------------
    print("\nExtracting mel spectrogram...")

    mel = extract_mel(
        waveform=waveform,
        sample_rate=sample_rate,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX,
    )

    # --------------------------------------------------
    # 3. Mel statistics
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("EXTRACTION RESULTS")
    print("=" * 60)

    print(f"Audio path   : {TEST_AUDIO}")
    print(f"Mel shape    : {mel.shape}")
    print(f"Mel dtype    : {mel.dtype}")
    print(f"Mel min      : {mel.min():.6f}")
    print(f"Mel max      : {mel.max():.6f}")
    print(f"Mel mean     : {mel.mean():.6f}")
    print(f"Mel std      : {mel.std():.6f}")
    print(f"Finite values: {np.isfinite(mel).all()}")

    # --------------------------------------------------
    # 4. Save mel spectrogram
    # --------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_PATH, mel)

    print(f"\nSaved to: {OUTPUT_PATH}")

    # --------------------------------------------------
    # 5. Basic assertions
    # --------------------------------------------------
    assert mel.ndim == 2, "Mel harus memiliki 2 dimensi."
    assert mel.shape[0] == N_MELS, "Jumlah mel bins tidak sesuai."
    assert mel.dtype == np.float32, "Dtype harus float32."
    assert np.isfinite(mel).all(), "Mel mengandung NaN atau Inf."

    print("\nMel spectrogram extraction test completed successfully.")


if __name__ == "__main__":
    main()
