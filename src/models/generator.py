
import torch
import torch.nn as nn

from src.models.adain import AdaptiveInstanceNorm1d


class AdaINResidualBlock(nn.Module):
    """
    Residual block with speaker-conditioned AdaIN.

    Input:
        x: [B, channels, T]
        speaker: [B, speaker_dim]

    Output:
        [B, channels, T]
    """

    def __init__(
        self,
        channels: int = 256,
        speaker_dim: int = 512,
        kernel_size: int = 3,
    ):
        super().__init__()

        padding = kernel_size // 2

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        self.adain1 = AdaptiveInstanceNorm1d(
            channels,
            speaker_dim,
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        self.adain2 = AdaptiveInstanceNorm1d(
            channels,
            speaker_dim,
        )

        self.activation = nn.LeakyReLU(
            negative_slope=0.2,
            inplace=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        speaker: torch.Tensor,
    ) -> torch.Tensor:

        residual = x

        out = self.conv1(x)
        out = self.adain1(out, speaker)
        out = self.activation(out)

        out = self.conv2(out)
        out = self.adain2(out, speaker)

        return self.activation(out + residual)


class AdaINGenerator(nn.Module):
    """
    AdaIN-based voice conversion generator.

    Input:
        content: [B, T, 768]
        speaker: [B, 512]

    Output:
        generated mel: [B, 80, T]
    """

    def __init__(
        self,
        content_dim: int = 768,
        speaker_dim: int = 512,
        hidden_dim: int = 256,
        mel_dim: int = 80,
        num_res_blocks: int = 4,
    ):
        super().__init__()

        self.content_dim = content_dim
        self.speaker_dim = speaker_dim
        self.hidden_dim = hidden_dim
        self.mel_dim = mel_dim

        # Content encoder.
        self.encoder = nn.Sequential(
            nn.Conv1d(
                content_dim,
                hidden_dim,
                kernel_size=7,
                padding=3,
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Speaker-conditioned residual blocks.
        self.residual_blocks = nn.ModuleList([
            AdaINResidualBlock(
                channels=hidden_dim,
                speaker_dim=speaker_dim,
            )
            for _ in range(num_res_blocks)
        ])

        # Mel decoder.
        self.decoder = nn.Sequential(
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=7,
                padding=3,
            ),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv1d(
                hidden_dim,
                mel_dim,
                kernel_size=7,
                padding=3,
            ),
        )

    def forward(
        self,
        content: torch.Tensor,
        speaker: torch.Tensor,
    ) -> torch.Tensor:

        if content.ndim != 3:
            raise ValueError(
                "Content must have shape [B,T,768]."
            )

        if speaker.ndim != 2:
            raise ValueError(
                "Speaker must have shape [B,512]."
            )

        # [B,T,768] -> [B,768,T]
        content = content.transpose(1, 2)

        # Content encoding.
        x = self.encoder(content)

        # Speaker-conditioned transformation.
        for block in self.residual_blocks:
            x = block(x, speaker)

        # Generate mel spectrogram.
        mel = self.decoder(x)

        return mel
