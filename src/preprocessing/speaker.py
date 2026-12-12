
import torch
import torch.nn as nn
import torch.nn.functional as F

from TTS.tts.layers.xtts.mel_processing import wav_to_mel_cloning


class SpeakerConsistencyLoss(nn.Module):

    def __init__(
        self,
        speaker_encoder,
        mel_stats,
        sample_rate=22050,
    ):
        super().__init__()

        self.speaker_encoder = speaker_encoder
        self.sample_rate = sample_rate

        self.register_buffer(
            "mel_stats",
            mel_stats.detach().clone(),
            persistent=False,
        )

        for parameter in self.speaker_encoder.parameters():
            parameter.requires_grad = False

        self.speaker_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.speaker_encoder.eval()
        return self

    def forward(self, converted_waveform, target_speaker):

        if converted_waveform.ndim != 3:
            raise ValueError(
                "converted_waveform must be [B, 1, T]"
            )

        if converted_waveform.shape[1] != 1:
            raise ValueError("Audio must be mono.")

        if target_speaker.ndim != 2:
            raise ValueError("target_speaker must be [B, 512]")

        if target_speaker.shape[1] != 512:
            raise ValueError("Speaker embedding must have 512 dimensions.")

        if converted_waveform.shape[0] != target_speaker.shape[0]:
            raise ValueError("Batch size mismatch.")

        waveform = converted_waveform.float()

        if not torch.isfinite(waveform).all():
            raise ValueError("Waveform contains NaN or Inf.")

        # Gunakan preprocessing mel XTTS yang sama
        # dengan preprocessing embedding target.
        mel = wav_to_mel_cloning(
            waveform,
            self.mel_stats,
        )

        # Jangan menggunakan torch.no_grad().
        # Gradient harus mengalir kembali ke generator.
        converted_embedding = self.speaker_encoder(
            mel,
            l2_norm=True,
        )

        target_speaker = target_speaker.detach()

        similarity = F.cosine_similarity(
            converted_embedding,
            target_speaker,
            dim=1,
            eps=1e-8,
        )

        return 1.0 - similarity.mean()
