
import torch
import torch.nn as nn


class AdaptiveInstanceNorm1d(nn.Module):
    """
    Adaptive Instance Normalization for 1D temporal features.

    Input:
        x: [B, C, T]
        speaker: [B, speaker_dim]

    Output:
        [B, C, T]
    """

    def __init__(
        self,
        channels: int,
        speaker_dim: int = 512,
        eps: float = 1e-5,
    ):
        super().__init__()

        self.channels = channels
        self.eps = eps

        # Generate scale and bias from speaker embedding.
        self.fc = nn.Linear(
            speaker_dim,
            channels * 2,
        )

        # Initialize scale near 1 and bias near 0.
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

        with torch.no_grad():
            self.fc.bias[:channels].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        speaker: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 3:
            raise ValueError(
                f"Expected x shape [B,C,T], got {x.shape}"
            )

        if speaker.ndim != 2:
            raise ValueError(
                "Expected speaker shape [B,speaker_dim], "
                f"got {speaker.shape}"
            )

        if x.shape[0] != speaker.shape[0]:
            raise ValueError(
                "Batch size mismatch between x and speaker."
            )

        # Instance statistics over temporal dimension.
        mean = x.mean(dim=2, keepdim=True)

        variance = x.var(
            dim=2,
            keepdim=True,
            unbiased=False,
        )

        normalized = (
            x - mean
        ) / torch.sqrt(variance + self.eps)

        # Speaker-conditioned scale and bias.
        style = self.fc(speaker)

        gamma, beta = style.chunk(2, dim=1)

        gamma = gamma.unsqueeze(-1)
        beta = beta.unsqueeze(-1)

        return gamma * normalized + beta