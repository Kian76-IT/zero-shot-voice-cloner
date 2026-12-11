
import torch
import torch.nn as nn
import torch.nn.functional as F


class AdversarialLoss(nn.Module):
    """
    Hinge GAN loss.

    Discriminator:
        L_D = mean(ReLU(1 - D(real)))
            + mean(ReLU(1 + D(fake)))

    Generator:
        L_G = -mean(D(fake))
    """

    def __init__(self):
        super().__init__()

    def discriminator_loss(self, real_scores, fake_scores):
        if real_scores.shape != fake_scores.shape:
            raise ValueError(
                f"Score shape mismatch: "
                f"real={real_scores.shape}, "
                f"fake={fake_scores.shape}"
            )

        loss_real = F.relu(1.0 - real_scores).mean()
        loss_fake = F.relu(1.0 + fake_scores).mean()

        return loss_real + loss_fake

    def generator_loss(self, fake_scores):
        return -fake_scores.mean()
