from pathlib import Path

import numpy as np

from src.preprocessing.audio import load_audio
from src.preprocessing.mel import extract_mel
from src.preprocessing.f0 import extract_f0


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
OUTPUT_PATH = OUTPUT_DIR / "f0_sample.npy"


# ======================================================
# AUDIO CONFIGURATION
# ======================================================

SAMPLE_RATE = 22050
HOP_LENGTH = 256

N_FFT = 1024
WIN_LENGTH = 1024
N_MELS = 80

F_MIN = 0.0
F_MAX = 8000.0


# ======================================================
# MAIN TEST
# ======================================================

def main():

    print("=" * 60)
    print("F0 EXTRACTION TEST")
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
    print(f"Audio path  : {TEST_AUDIO}")
    print(f"Sample rate : {sample_rate}")
    print(f"Duration    : {len(waveform) / sample_rate:.4f} seconds")

    # --------------------------------------------------
    # 2. Extract mel untuk mendapatkan target frame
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

    target_frames = mel.shape[1]

    print(f"Mel shape    : {mel.shape}")
    print(f"Target frames: {target_frames}")

    # --------------------------------------------------
    # 3. Extract F0
    # --------------------------------------------------
    print("\nExtracting F0 using WORLD...")

    f0_features = extract_f0(
        waveform=waveform,
        sample_rate=sample_rate,
        hop_length=HOP_LENGTH,
        target_frames=target_frames,
        f0_floor=50.0,
        f0_ceil=500.0,
    )

    # --------------------------------------------------
    # 4. Pisahkan channel
    # --------------------------------------------------
    normalized_log_f0 = f0_features[:, 0]
    voiced_flag = f0_features[:, 1]

    voiced_count = int(np.sum(voiced_flag == 1.0))
    unvoiced_count = int(np.sum(voiced_flag == 0.0))

    # --------------------------------------------------
    # 5. Hasil ekstraksi
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("EXTRACTION RESULTS")
    print("=" * 60)

    print(f"Audio path       : {TEST_AUDIO}")
    print(f"F0 shape         : {f0_features.shape}")
    print(f"F0 dtype         : {f0_features.dtype}")

    print(f"F0 min           : {normalized_log_f0.min():.6f}")
    print(f"F0 max           : {normalized_log_f0.max():.6f}")
    print(f"F0 mean          : {normalized_log_f0.mean():.6f}")
    print(f"F0 std           : {normalized_log_f0.std():.6f}")

    print(f"Voiced frames    : {voiced_count}")
    print(f"Unvoiced frames  : {unvoiced_count}")

    if target_frames > 0:
        voiced_percentage = (
            voiced_count / target_frames
        ) * 100.0
    else:
        voiced_percentage = 0.0

    print(f"Voiced percentage: {voiced_percentage:.2f}%")
    print(f"Finite values    : {np.isfinite(f0_features).all()}")

    # --------------------------------------------------
    # 6. Simpan hasil
    # --------------------------------------------------
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    np.save(OUTPUT_PATH, f0_features)

    print(f"\nSaved to: {OUTPUT_PATH}")

    # --------------------------------------------------
    # 7. Validasi output
    # --------------------------------------------------
    assert f0_features.ndim == 2
    assert f0_features.shape == (target_frames, 2)
    assert f0_features.dtype == np.float32
    assert np.isfinite(f0_features).all()

    assert np.all(
        (voiced_flag == 0.0) | (voiced_flag == 1.0)
    ), "Voiced flag harus bernilai 0 atau 1."

    assert np.all(
        normalized_log_f0[voiced_flag == 0.0] == 0.0
    ), "Frame unvoiced harus memiliki normalized log-F0 = 0."

    print("\nF0 extraction test completed successfully.")


if __name__ == "__main__":
    main()