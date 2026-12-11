
import torch
import torch.nn as nn


class FeatureMatchingLoss(nn.Module):
    """
    Feature matching loss between real and generated mel features.

    Inputs:
        real_features: list of discriminator feature maps
        fake_features: list of discriminator feature maps
    """

    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, real_features, fake_features):

        if len(real_features) != len(fake_features):
            raise ValueError(
                "Real and fake feature lists must have equal length."
            )

        if len(real_features) == 0:
            raise ValueError("Feature lists cannot be empty.")

        total_loss = 0.0

        for real, fake in zip(real_features, fake_features):

            if real.shape != fake.shape:
                raise ValueError(
                    f"Feature shape mismatch: "
                    f"real={real.shape}, fake={fake.shape}"
                )

            # Stop gradients from flowing into the discriminator
            real = real.detach()

            total_loss = total_loss + self.l1(fake, real)

        return total_loss
