
from pathlib import Path

import numpy as np
import soundfile as sf
import librosa


def load_audio(
    audio_path: str | Path,
    target_sample_rate: int = 22050,
    expected_input_sample_rate: int = 24000,
) -> tuple[np.ndarray, int]:
    """
    Load audio, convert to mono, resample, and validate.

    Returns:
        waveform: float32 array with shape [num_samples]
        sample_rate: target sample rate
    """

    audio_path = Path(audio_path)

    if not audio_path.exists():
        raise FileNotFoundError(
            f"Audio file tidak ditemukan: {audio_path}"
        )

    # Load WAV tanpa normalisasi otomatis.
    waveform, sample_rate = sf.read(
        audio_path,
        dtype="float32",
    )

    # Pastikan sample rate input sesuai dataset.
    if sample_rate != expected_input_sample_rate:
        raise ValueError(
            f"Expected {expected_input_sample_rate} Hz, "
            f"got {sample_rate} Hz: {audio_path}"
        )

    # Stereo atau multichannel menjadi mono.
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1)

    if waveform.ndim != 1:
        raise ValueError(
            f"Invalid audio shape: {waveform.shape}"
        )

    # Validasi nilai waveform.
    if waveform.size == 0:
        raise ValueError("Audio kosong.")

    if not np.isfinite(waveform).all():
        raise ValueError("Audio mengandung NaN atau Inf.")

    # Resampling jika sample rate berbeda.
    if sample_rate != target_sample_rate:
        waveform = librosa.resample(
            waveform,
            orig_sr=sample_rate,
            target_sr=target_sample_rate,
        )

    waveform = np.asarray(
        waveform,
        dtype=np.float32,
    )

    if not np.isfinite(waveform).all():
        raise ValueError("Hasil resampling tidak valid.")

    return waveform, target_sample_rate


def get_audio_info(
    waveform: np.ndarray,
    sample_rate: int,
) -> dict:
    """Mengambil informasi dasar waveform."""

    return {
        "sample_rate": sample_rate,
        "num_samples": len(waveform),
        "duration": len(waveform) / sample_rate,
        "peak": float(np.max(np.abs(waveform))),
        "rms": float(np.sqrt(np.mean(waveform ** 2))),
    }
