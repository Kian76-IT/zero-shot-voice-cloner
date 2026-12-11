
import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator for mel spectrograms.

    Input:
        mel: [B, 80, T]

    Output:
        patch_scores: [B, 1, F, T']
        features: intermediate feature maps
    """

    def __init__(
        self,
        mel_dim: int = 80,
        base_channels: int = 64,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            # Layer 1
            nn.Sequential(
                nn.Conv2d(
                    1,
                    base_channels,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                ),
                nn.LeakyReLU(0.2, inplace=True),
            ),

            # Layer 2
            nn.Sequential(
                nn.Conv2d(
                    base_channels,
                    base_channels * 2,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(base_channels * 2),
                nn.LeakyReLU(0.2, inplace=True),
            ),

            # Layer 3
            nn.Sequential(
                nn.Conv2d(
                    base_channels * 2,
                    base_channels * 4,
                    kernel_size=4,
                    stride=2,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(base_channels * 4),
                nn.LeakyReLU(0.2, inplace=True),
            ),

            # Layer 4
            nn.Sequential(
                nn.Conv2d(
                    base_channels * 4,
                    base_channels * 8,
                    kernel_size=4,
                    stride=1,
                    padding=1,
                    bias=False,
                ),
                nn.InstanceNorm2d(base_channels * 8),
                nn.LeakyReLU(0.2, inplace=True),
            ),
        ])

        self.classifier = nn.Conv2d(
            base_channels * 8,
            1,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    def forward(self, mel):

        if mel.ndim != 3:
            raise ValueError(
                f"Expected mel [B,80,T], got {mel.shape}"
            )

        if mel.shape[1] != 80:
            raise ValueError(
                f"Expected 80 mel channels, got {mel.shape[1]}"
            )

        # [B,80,T] -> [B,1,80,T]
        x = mel.unsqueeze(1)

        features = []

        for layer in self.layers:
            x = layer(x)
            features.append(x)

        patch_scores = self.classifier(x)

        return patch_scores, features
