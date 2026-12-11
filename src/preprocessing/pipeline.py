
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.preprocessing.audio import load_audio
from src.preprocessing.hubert import HubertContentExtractor
from src.preprocessing.mel import extract_mel
from src.preprocessing.f0 import extract_f0
from src.preprocessing.speaker import XTTSpeakerEncoder


class PreprocessingPipeline:
    """
    Preprocessing pipeline untuk satu utterance.

    Features:
        content : (T, 768)
        mel     : (80, T)
        f0      : (T, 2)
        speaker : (512,)
    """

    def __init__(self):
        print("=" * 60)
        print("INITIALIZING PREPROCESSING PIPELINE")
        print("=" * 60)

        # HuBERT Base, hidden layer 9.
        self.hubert = HubertContentExtractor(
            model_name="facebook/hubert-base-ls960",
            layer=9,
        )

        # XTTS-v2 speaker encoder.
        self.speaker_encoder = XTTSpeakerEncoder()

        print("\nPreprocessing pipeline ready.")

    @staticmethod
    def align_content(
        content: np.ndarray,
        target_frames: int,
    ) -> np.ndarray:
        """
        Align HuBERT content frames to mel frame count
        using linear interpolation over relative positions.

        Input:
            content: (T_hubert, 768)

        Output:
            (T_target, 768)
        """

        content = np.asarray(content, dtype=np.float32)

        if content.ndim != 2:
            raise ValueError(
                f"Content must be 2D, got {content.shape}"
            )

        if content.shape[0] == 0:
            raise ValueError("HuBERT content is empty.")

        if content.shape[1] != 768:
            raise ValueError(
                f"Expected 768 HuBERT dimensions, got {content.shape[1]}"
            )

        if target_frames <= 0:
            raise ValueError("target_frames must be positive.")

        if content.shape[0] == target_frames:
            return content

        old_positions = np.linspace(
            0.0,
            1.0,
            num=content.shape[0],
        )

        new_positions = np.linspace(
            0.0,
            1.0,
            num=target_frames,
        )

        aligned = np.empty(
            (target_frames, content.shape[1]),
            dtype=np.float32,
        )

        for dim in range(content.shape[1]):
            aligned[:, dim] = np.interp(
                new_positions,
                old_positions,
                content[:, dim],
            )

        return aligned

    def process(
        self,
        audio_path: str | Path,
        utt_id: str,
        speaker_id: str,
        verbose: bool = True,
    ) -> dict:
        """
        Process one audio utterance.

        Args:
            audio_path: Path to original WAV file.
            utt_id: Utterance ID.
            speaker_id: Speaker ID.
            verbose: Print detailed processing information.

        Returns:
            Dictionary containing mel, content, f0,
            speaker, utt_id, and speaker_id.
        """

        audio_path = Path(audio_path)

        def log(*args, **kwargs):
            if verbose:
                print(*args, **kwargs)

        log("\n" + "=" * 60)
        log(f"PROCESSING: {utt_id}")
        log("=" * 60)

        if not audio_path.is_file():
            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        # --------------------------------------------------
        # 1. Load audio: 24 kHz -> 22.05 kHz
        # --------------------------------------------------

        waveform, sample_rate = load_audio(audio_path)

        log(f"Audio shape: {waveform.shape}")
        log(f"Sample rate: {sample_rate}")

        # --------------------------------------------------
        # 2. Extract HuBERT content at 16 kHz
        # --------------------------------------------------

        hubert_waveform = self.hubert.load_audio(audio_path)

        content = self.hubert.extract(hubert_waveform)

        log(f"Original HuBERT shape: {content.shape}")

        # --------------------------------------------------
        # 3. Extract mel spectrogram at 22.05 kHz
        # --------------------------------------------------

        mel = extract_mel(
            waveform=waveform,
            sample_rate=sample_rate,
        )

        target_frames = mel.shape[1]

        log(f"Mel shape: {mel.shape}")

        # --------------------------------------------------
        # 4. Align HuBERT frames with mel frames
        # --------------------------------------------------

        content = self.align_content(
            content=content,
            target_frames=target_frames,
        )

        log(f"Aligned content shape: {content.shape}")

        # --------------------------------------------------
        # 5. Extract F0 and voiced flag
        # --------------------------------------------------

        f0 = extract_f0(
            waveform=waveform,
            sample_rate=sample_rate,
            hop_length=256,
            target_frames=target_frames,
        )

        log(f"F0 shape: {f0.shape}")

        # --------------------------------------------------
        # 6. Extract XTTS-v2 speaker embedding
        # --------------------------------------------------

        speaker = self.speaker_encoder.extract(
            waveform=waveform,
            sample_rate=sample_rate,
        )

        log(f"Speaker shape: {speaker.shape}")

        # --------------------------------------------------
        # 7. Convert to expected dtypes
        # --------------------------------------------------

        features = {
            "mel": np.asarray(mel, dtype=np.float32),
            "content": np.asarray(content, dtype=np.float32),
            "f0": np.asarray(f0, dtype=np.float32),
            "speaker": np.asarray(speaker, dtype=np.float32),
        }

        # --------------------------------------------------
        # 8. Validate dimensions
        # --------------------------------------------------

        expected_shapes = {
            "mel": (80, target_frames),
            "content": (target_frames, 768),
            "f0": (target_frames, 2),
            "speaker": (512,),
        }

        for name, expected_shape in expected_shapes.items():
            actual_shape = features[name].shape

            if actual_shape != expected_shape:
                raise ValueError(
                    f"{name} shape mismatch: "
                    f"expected {expected_shape}, got {actual_shape}"
                )

        # --------------------------------------------------
        # 9. Validate numerical values
        # --------------------------------------------------

        for name, value in features.items():
            if not np.isfinite(value).all():
                raise ValueError(
                    f"Feature {name} contains NaN or Inf."
                )

        log("\nAll features validated successfully.")

        return {
            **features,
            "utt_id": str(utt_id),
            "speaker_id": str(speaker_id),
        }

    @staticmethod
    def save_cache(
        features: dict,
        output_path: str | Path,
        verbose: bool = True,
    ) -> None:
        """
        Save extracted features into compressed NPZ.

        Dtypes:
            mel     : float32
            content : float16
            f0      : float32
            speaker : float32
        """

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Validate required keys before saving.
        required_keys = {
            "mel",
            "content",
            "f0",
            "speaker",
            "utt_id",
            "speaker_id",
        }

        missing_keys = required_keys - set(features.keys())

        if missing_keys:
            raise ValueError(
                f"Missing cache fields: {sorted(missing_keys)}"
            )

        # Use a temporary file to avoid incomplete cache files.
        temp_path = output_path.with_name(
            output_path.stem + ".tmp.npz"
        )

        try:
            np.savez_compressed(
                temp_path,
                mel=np.asarray(
                    features["mel"],
                    dtype=np.float32,
                ),
                content=np.asarray(
                    features["content"],
                    dtype=np.float16,
                ),
                f0=np.asarray(
                    features["f0"],
                    dtype=np.float32,
                ),
                speaker=np.asarray(
                    features["speaker"],
                    dtype=np.float32,
                ),
                utt_id=np.asarray(
                    str(features["utt_id"])
                ),
                speaker_id=np.asarray(
                    str(features["speaker_id"])
                ),
            )

            # Atomic replacement after successful write.
            temp_path.replace(output_path)

        finally:
            # Clean up temporary file if saving failed.
            if temp_path.exists():
                temp_path.unlink()

        if verbose:
            print(f"Cache saved: {output_path}")
