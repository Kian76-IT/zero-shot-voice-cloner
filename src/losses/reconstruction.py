
import torch
import torch.nn as nn


class MelReconstructionLoss(nn.Module):
    """
    L1 reconstruction loss for mel spectrograms.

    Expected input:
        real_mel: [B, 80, T]
        fake_mel: [B, 80, T]
    """

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, fake_mel, real_mel):
        if fake_mel.shape != real_mel.shape:
            raise ValueError(
                f"Mel shape mismatch: "
                f"fake={fake_mel.shape}, real={real_mel.shape}"
            )

        if fake_mel.ndim != 3:
            raise ValueError(
                "Mel tensors must have shape [B, 80, T]"
            )

        return self.l1(fake_mel, real_mel)
