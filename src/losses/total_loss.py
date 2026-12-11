
import torch
import torch.nn as nn


class GeneratorTotalLoss(nn.Module):
    """
    Combines individual losses for Generator optimization.

    Required:
        mel_loss
        adversarial_loss
        feature_matching_loss

    Optional:
        content_loss
        speaker_loss
    """

    def __init__(
        self,
        lambda_mel=45.0,
        lambda_adv=1.0,
        lambda_feature=10.0,
        lambda_content=1.0,
        lambda_speaker=1.0,
    ):
        super().__init__()

        self.lambda_mel = lambda_mel
        self.lambda_adv = lambda_adv
        self.lambda_feature = lambda_feature
        self.lambda_content = lambda_content
        self.lambda_speaker = lambda_speaker

    def forward(
        self,
        mel_loss,
        adversarial_loss,
        feature_matching_loss,
        content_loss=None,
        speaker_loss=None,
    ):

        components = {
            "mel": mel_loss,
            "adversarial": adversarial_loss,
            "feature_matching": feature_matching_loss,
        }

        if content_loss is not None:
            components["content"] = content_loss

        if speaker_loss is not None:
            components["speaker"] = speaker_loss

        # Validate all supplied loss values.
        for name, value in components.items():

            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{name} loss must be a torch.Tensor"
                )

            if value.numel() != 1:
                raise ValueError(
                    f"{name} loss must be a scalar"
                )

            if not torch.isfinite(value).all():
                raise ValueError(
                    f"{name} loss contains NaN or Inf"
                )

        total = (
            self.lambda_mel * mel_loss
            + self.lambda_adv * adversarial_loss
            + self.lambda_feature * feature_matching_loss
        )

        if content_loss is not None:
            total = total + self.lambda_content * content_loss

        if speaker_loss is not None:
            total = total + self.lambda_speaker * speaker_loss

        losses = {
            "total": total,
            "mel": mel_loss,
            "adversarial": adversarial_loss,
            "feature_matching": feature_matching_loss,
        }

        if content_loss is not None:
            losses["content"] = content_loss

        if speaker_loss is not None:
            losses["speaker"] = speaker_loss

        return losses
