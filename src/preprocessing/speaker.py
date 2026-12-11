from __future__ import annotations

import numpy as np
import torch
from TTS.api import TTS


class XTTSpeakerEncoder:
    """
    Speaker embedding extractor menggunakan speaker encoder XTTS-v2.

    Output:
        Speaker embedding dengan shape (512,)
    """

    def __init__(
        self,
        model_name: str = "tts_models/multilingual/multi-dataset/xtts_v2",
        use_cuda: bool | None = None,
    ):
        if use_cuda is None:
            use_cuda = torch.cuda.is_available()

        self.device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"

        print(f"Loading XTTS-v2 model...")
        print(f"Device: {self.device}")

        # Download model otomatis pada penggunaan pertama.
        self.tts = TTS(
            model_name=model_name,
            progress_bar=True,
            gpu=(self.device == "cuda"),
        )

        # Ambil model XTTS dari TTS Synthesizer.
        self.model = self.tts.synthesizer.tts_model
        self.model.eval()

        print("XTTS-v2 successfully loaded.")

    @torch.inference_mode()
    def extract(self, waveform: np.ndarray, sample_rate: int = 22050) -> np.ndarray:
        """
        Menghasilkan speaker embedding dari waveform mono.

        Args:
            waveform: Audio mono berbentuk (samples,)
            sample_rate: Sample rate waveform.

        Returns:
            numpy array float32 dengan shape (512,)
        """

        waveform = np.asarray(waveform, dtype=np.float32)

        if waveform.ndim != 1:
            raise ValueError("Waveform harus berupa audio mono 1D.")

        if waveform.size == 0:
            raise ValueError("Waveform kosong.")

        if not np.isfinite(waveform).all():
            raise ValueError("Waveform mengandung NaN atau Inf.")

        if sample_rate <= 0:
            raise ValueError("Sample rate harus lebih besar dari 0.")

        # XTTS menerima audio dengan shape [batch, samples].
        audio_tensor = torch.from_numpy(waveform).unsqueeze(0)

        # Method XTTS akan melakukan resampling internal ke 16 kHz.
        embedding = self.model.get_speaker_embedding(
            audio_tensor,
            sr=sample_rate,
        )

        # Output XTTS umumnya [1, 512, 1].
        embedding = embedding.squeeze(0).squeeze(-1)

        embedding = embedding.detach().cpu().numpy().astype(np.float32)

        if embedding.shape != (512,):
            raise ValueError(
                f"Dimensi speaker embedding tidak sesuai: {embedding.shape}"
            )

        if not np.isfinite(embedding).all():
            raise ValueError("Speaker embedding mengandung NaN atau Inf.")

        return embedding
