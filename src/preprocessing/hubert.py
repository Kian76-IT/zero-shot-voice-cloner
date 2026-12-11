
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from transformers import AutoFeatureExtractor, HubertModel


class HubertContentExtractor:
    """
    Extract speech content features using HuBERT Base.

    Input:
        Audio waveform, originally sampled at 24 kHz.

    Output:
        Content features with shape (T, 768).
    """

    def __init__(
        self,
        model_name: str = "facebook/hubert-base-ls960",
        layer: int = 9,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.layer = layer
        self.sample_rate = 16000
        self.output_dim = 768

        # Select device automatically.
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        print(f"Loading HuBERT model: {model_name}")
        print(f"Device: {self.device}")

        # Load the feature extractor.
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            model_name
        )

        # Load pretrained HuBERT.
        self.model = HubertModel.from_pretrained(
            model_name
        )

        self.model.to(self.device)
        self.model.eval()

        # Freeze all HuBERT parameters.
        for parameter in self.model.parameters():
            parameter.requires_grad = False

        print("HuBERT model successfully loaded.")

    def load_audio(self, audio_path: str | Path) -> np.ndarray:
        """
        Read audio and resample it to 16 kHz.
        """

        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(
                f"Audio not found: {audio_path}"
            )

        waveform, original_sr = sf.read(
            audio_path,
            dtype="float32"
        )

        # Convert stereo to mono.
        if waveform.ndim == 2:
            waveform = np.mean(waveform, axis=1)

        if waveform.ndim != 1:
            raise ValueError(
                f"Expected mono waveform, got shape {waveform.shape}"
            )

        if waveform.size == 0:
            raise ValueError("Audio is empty.")

        if not np.isfinite(waveform).all():
            raise ValueError("Audio contains NaN or Inf.")

        # HuBERT Base requires 16 kHz audio.
        if original_sr != self.sample_rate:
            waveform = librosa.resample(
                waveform,
                orig_sr=original_sr,
                target_sr=self.sample_rate,
            )

        return np.asarray(waveform, dtype=np.float32)

    @torch.inference_mode()
    def extract(self, waveform: np.ndarray) -> np.ndarray:
        """
        Extract hidden representations from the selected layer.

        Returns:
            NumPy array with shape (T, 768).
        """

        waveform = np.asarray(waveform, dtype=np.float32)

        if waveform.ndim != 1:
            raise ValueError(
                f"Expected 1D waveform, got {waveform.shape}"
            )

        if waveform.size == 0:
            raise ValueError("Waveform is empty.")

        # Prepare input for HuBERT.
        inputs = self.feature_extractor(
            waveform,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )

        input_values = inputs.input_values.to(self.device)

        # Forward pass.
        outputs = self.model(
            input_values,
            output_hidden_states=True,
        )

        hidden_states = outputs.hidden_states

        if hidden_states is None:
            raise RuntimeError(
                "HuBERT did not return hidden states."
            )

        if not 0 <= self.layer < len(hidden_states):
            raise ValueError(
                f"Invalid layer {self.layer}. "
                f"Available indices: 0-{len(hidden_states) - 1}"
            )

        # Hugging Face hidden_states:
        # index 0 = feature projection / embedding output
        # index 1 onward = Transformer layer outputs.
        features = hidden_states[self.layer]

        # Remove batch dimension: (1, T, 768) -> (T, 768).
        features = features.squeeze(0)

        features = features.cpu().numpy()
        features = np.asarray(features, dtype=np.float32)

        if features.ndim != 2:
            raise RuntimeError(
                f"Unexpected feature shape: {features.shape}"
            )

        if features.shape[1] != self.output_dim:
            raise RuntimeError(
                f"Expected dimension {self.output_dim}, "
                f"got {features.shape[1]}"
            )

        if not np.isfinite(features).all():
            raise RuntimeError(
                "Extracted features contain NaN or Inf."
            )

        return features

    def extract_from_file(
        self,
        audio_path: str | Path,
    ) -> np.ndarray:
        """
        Load audio and extract HuBERT features.
        """

        waveform = self.load_audio(audio_path)
        return self.extract(waveform)
