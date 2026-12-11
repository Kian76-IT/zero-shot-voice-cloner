
from __future__ import annotations

import numpy as np
import torch

from speechbrain.lobes.models.FastSpeech2 import mel_spectogram


def extract_mel(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    win_length: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float = 8000.0,
    log_floor: float = 1e-5,
) -> np.ndarray:
    """
    Extract log-mel spectrogram using the official
    SpeechBrain mel frontend for HiFi-GAN LibriTTS.

    Returns:
        np.ndarray: (n_mels, T), float32
    """

    waveform = np.asarray(waveform, dtype=np.float32)

    if waveform.ndim != 1:
        raise ValueError(
            f"Waveform must be mono (1D), got {waveform.shape}"
        )

    if waveform.size == 0:
        raise ValueError("Waveform is empty.")

    if not np.isfinite(waveform).all():
        raise ValueError("Waveform contains NaN or Inf.")

    if sample_rate != 22050:
        raise ValueError(
            f"Expected 22050 Hz, got {sample_rate} Hz."
        )

    if n_fft != 1024 or win_length != 1024:
        raise ValueError("HiFi-GAN requires n_fft=1024 and win_length=1024.")

    if hop_length != 256 or n_mels != 80:
        raise ValueError("HiFi-GAN requires hop_length=256 and n_mels=80.")

    if f_min != 0.0 or f_max != 8000.0:
        raise ValueError("HiFi-GAN requires f_min=0 and f_max=8000.")

    if log_floor <= 0:
        raise ValueError("log_floor must be positive.")

    # Convert NumPy waveform to a CPU tensor.
    audio_tensor = torch.from_numpy(waveform)

    # Official SpeechBrain mel frontend.
    mel, _ = mel_spectogram(
        audio=audio_tensor,
        sample_rate=sample_rate,
        hop_length=hop_length,
        win_length=win_length,
        n_fft=n_fft,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        power=1,
        normalized=False,
        min_max_energy_norm=True,
        norm="slaney",
        mel_scale="slaney",
        compression=True,
    )

    mel = mel.detach().cpu().numpy()
    mel = np.asarray(mel, dtype=np.float32)

    if mel.ndim != 2 or mel.shape[0] != n_mels:
        raise RuntimeError(
            f"Unexpected mel shape: {mel.shape}"
        )

    if not np.isfinite(mel).all():
        raise ValueError("Mel contains NaN or Inf.")

    return mel
