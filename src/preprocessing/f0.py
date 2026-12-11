from __future__ import annotations

import numpy as np
import pyworld


def extract_f0(
    waveform: np.ndarray,
    sample_rate: int = 22050,
    hop_length: int = 256,
    target_frames: int | None = None,
    f0_floor: float = 50.0,
    f0_ceil: float = 500.0,
) -> np.ndarray:
    """
    Extract F0 features menggunakan WORLD (pyworld).

    Output:
        Shape (T, 2), dtype float32.

        Channel 0: normalized log-F0.
        Channel 1: voiced/unvoiced flag (1 atau 0).

    target_frames:
        Jumlah frame target, biasanya diambil dari mel spectrogram.
        Jika diberikan, fitur F0 akan diselaraskan ke jumlah frame ini.
    """

    # --------------------------------------------------
    # 1. Validasi waveform
    # --------------------------------------------------
    waveform = np.asarray(waveform, dtype=np.float64)

    if waveform.ndim != 1:
        raise ValueError(
            f"Waveform harus mono (1D), shape diterima: {waveform.shape}"
        )

    if waveform.size == 0:
        raise ValueError("Waveform kosong.")

    if not np.isfinite(waveform).all():
        raise ValueError("Waveform mengandung NaN atau Inf.")

    if sample_rate <= 0 or hop_length <= 0:
        raise ValueError("sample_rate dan hop_length harus positif.")

    if f0_floor <= 0 or f0_ceil <= f0_floor:
        raise ValueError("Rentang F0 tidak valid.")

    if target_frames is not None and target_frames <= 0:
        raise ValueError("target_frames harus lebih besar dari 0.")

    # --------------------------------------------------
    # 2. Tentukan frame period dalam milidetik
    # --------------------------------------------------
    frame_period = 1000.0 * hop_length / sample_rate

    # --------------------------------------------------
    # 3. Ekstraksi F0 menggunakan WORLD DIO
    # --------------------------------------------------
    f0_raw, time_axis = pyworld.dio(
        waveform,
        fs=sample_rate,
        f0_floor=f0_floor,
        f0_ceil=f0_ceil,
        frame_period=frame_period,
    )

    # Refinement hasil estimasi DIO
    f0_refined = pyworld.stonemask(
        waveform,
        f0_raw,
        time_axis,
        fs=sample_rate,
    )

    f0_raw = np.asarray(f0_refined, dtype=np.float64)
    time_axis = np.asarray(time_axis, dtype=np.float64)

    if f0_raw.size == 0 or time_axis.size == 0:
        raise RuntimeError("WORLD tidak menghasilkan frame F0.")

    if not np.isfinite(f0_raw).all():
        raise RuntimeError("F0 mengandung NaN atau Inf.")

    # --------------------------------------------------
    # 4. Tentukan frame voiced / unvoiced
    # --------------------------------------------------
    voiced_raw = (
        (f0_raw >= f0_floor)
        & (f0_raw <= f0_ceil)
    )

    # --------------------------------------------------
    # 5. Tentukan jumlah frame target
    # --------------------------------------------------
    if target_frames is None:
        target_frames = len(f0_raw)

    # Waktu tengah setiap frame mel.
    target_times = (
        np.arange(target_frames, dtype=np.float64)
        * hop_length
        / sample_rate
    )

    # --------------------------------------------------
    # 6. Align F0 dengan frame mel
    # --------------------------------------------------
    # Gunakan interpolasi hanya pada titik F0 voiced.
    voiced_times = time_axis[voiced_raw]
    voiced_f0 = f0_raw[voiced_raw]

    aligned_f0 = np.zeros(target_frames, dtype=np.float64)
    aligned_voiced = np.zeros(target_frames, dtype=np.float32)

    if voiced_times.size > 0:

        # Interpolasi log-F0 pada titik voiced.
        voiced_log_f0 = np.log(voiced_f0)

        interpolated_log_f0 = np.interp(
            target_times,
            voiced_times,
            voiced_log_f0,
        )

        # Tentukan status voiced berdasarkan frame WORLD terdekat.
        right_indices = np.searchsorted(
            time_axis,
            target_times,
            side="left",
        )

        right_indices = np.clip(
            right_indices,
            0,
            len(time_axis) - 1,
        )

        left_indices = np.clip(
            right_indices - 1,
            0,
            len(time_axis) - 1,
        )

        left_distance = np.abs(
            target_times - time_axis[left_indices]
        )

        right_distance = np.abs(
            target_times - time_axis[right_indices]
        )

        nearest_indices = np.where(
            left_distance <= right_distance,
            left_indices,
            right_indices,
        )

        aligned_voiced = voiced_raw[nearest_indices].astype(np.float32)

        # Hanya frame voiced yang menyimpan nilai log-F0.
        aligned_f0[aligned_voiced == 1.0] = (
            interpolated_log_f0[aligned_voiced == 1.0]
        )

    # --------------------------------------------------
    # 7. Normalisasi log-F0
    # --------------------------------------------------
    voiced_mask = aligned_voiced == 1.0

    normalized_log_f0 = np.zeros(
        target_frames,
        dtype=np.float64,
    )

    if np.any(voiced_mask):

        voiced_values = aligned_f0[voiced_mask]

        mean_f0 = np.mean(voiced_values)
        std_f0 = np.std(voiced_values)

        # Hindari pembagian dengan nol.
        if std_f0 < 1e-8:
            std_f0 = 1.0

        normalized_log_f0[voiced_mask] = (
            voiced_values - mean_f0
        ) / std_f0

    # Frame unvoiced tetap bernilai 0.
    normalized_log_f0[~voiced_mask] = 0.0

    # --------------------------------------------------
    # 8. Gabungkan menjadi dua channel
    # --------------------------------------------------
    features = np.stack(
        [
            normalized_log_f0,
            aligned_voiced,
        ],
        axis=1,
    )

    features = np.asarray(features, dtype=np.float32)

    if not np.isfinite(features).all():
        raise RuntimeError("Output F0 mengandung NaN atau Inf.")

    if features.shape != (target_frames, 2):
        raise RuntimeError(
            f"Shape F0 tidak sesuai: {features.shape}"
        )

    return features