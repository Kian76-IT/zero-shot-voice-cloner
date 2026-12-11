
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio


class SpeakerConsistencyLoss(nn.Module):
    """
    Speaker consistency loss using the pretrained XTTS-v2
    ResNetSpeakerEncoder.

    Args:
        speaker_encoder:
            Pretrained XTTS ResNetSpeakerEncoder.
        source_sample_rate:
            Sample rate of generated waveform (HiFi-GAN): 22050 Hz.
        encoder_sample_rate:
            XTTS speaker encoder sample rate: 16000 Hz.

    Inputs:
        converted_waveform: [B, 1, T]
        target_speaker:     [B, 512]

    Important:
        - Speaker encoder parameters are frozen.
        - Gradient through the encoder input is preserved.
        - Target speaker embedding comes from the dataset cache.
    """

    def __init__(
        self,
        speaker_encoder,
        source_sample_rate=22050,
        encoder_sample_rate=16000,
    ):
        super().__init__()

        self.speaker_encoder = speaker_encoder

        self.source_sample_rate = source_sample_rate
        self.encoder_sample_rate = encoder_sample_rate

        # Freeze pretrained speaker encoder parameters.
        for param in self.speaker_encoder.parameters():
            param.requires_grad = False

        self.speaker_encoder.eval()

    def train(self, mode=True):
        """
        Keep pretrained speaker encoder in evaluation mode,
        even when the parent training module enters train mode.
        """
        super().train(mode)
        self.speaker_encoder.eval()
        return self

    def forward(self, converted_waveform, target_speaker):

        if converted_waveform.ndim != 3:
            raise ValueError(
                "converted_waveform must have shape [B, 1, T]"
            )

        if converted_waveform.shape[1] != 1:
            raise ValueError(
                "converted_waveform must be mono audio"
            )

        if target_speaker.ndim != 2:
            raise ValueError(
                "target_speaker must have shape [B, 512]"
            )

        if target_speaker.shape[1] != 512:
            raise ValueError(
                "Target speaker embedding dimension must be 512"
            )

        if converted_waveform.shape[0] != target_speaker.shape[0]:
            raise ValueError("Batch size mismatch")

        if not torch.isfinite(converted_waveform).all():
            raise ValueError("Converted waveform contains NaN or Inf")

        if not torch.isfinite(target_speaker).all():
            raise ValueError("Target speaker contains NaN or Inf")

        # Resample generated audio to XTTS speaker encoder rate.
        if self.source_sample_rate != self.encoder_sample_rate:
            waveform = torchaudio.functional.resample(
                converted_waveform,
                orig_freq=self.source_sample_rate,
                new_freq=self.encoder_sample_rate,
            )
        else:
            waveform = converted_waveform

        # Clone to avoid modifying the caller's tensor metadata.
        waveform = waveform.clone().contiguous()

        # IMPORTANT:
        # Do not use torch.no_grad() here.
        # Gradients must flow through the frozen encoder
        # back to the generated waveform and Generator.
        converted_embedding = self.speaker_encoder(
            waveform,
            l2_norm=True,
        )

        if converted_embedding.shape != target_speaker.shape:
            raise ValueError(
                f"Embedding shape mismatch: "
                f"converted={converted_embedding.shape}, "
                f"target={target_speaker.shape}"
            )

        target_speaker = target_speaker.detach()

        similarity = F.cosine_similarity(
            converted_embedding,
            target_speaker,
            dim=1,
            eps=1e-8,
        )

        return 1.0 - similarity.mean()
