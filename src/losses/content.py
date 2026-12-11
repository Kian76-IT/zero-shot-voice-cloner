
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentConsistencyLoss(nn.Module):
    """
    Content consistency loss using HuBERT features.

    Expected input:
        source_content:    [B, T_source, 768]
        converted_content: [B, T_converted, 768]

    Optional:
        lengths: [B] valid source feature lengths.

    IMPORTANT:
        converted_content must retain its computational
        graph back to the generated mel and Generator.
    """

    def __init__(self, content_dim=768):
        super().__init__()

        self.content_dim = content_dim

    def forward(
        self,
        source_content,
        converted_content,
        lengths=None,
    ):

        if source_content.ndim != 3:
            raise ValueError(
                "source_content must have shape [B, T, C]"
            )

        if converted_content.ndim != 3:
            raise ValueError(
                "converted_content must have shape [B, T, C]"
            )

        if source_content.shape[0] != converted_content.shape[0]:
            raise ValueError("Batch size mismatch.")

        if source_content.shape[2] != self.content_dim:
            raise ValueError("Invalid source content dimension.")

        if converted_content.shape[2] != self.content_dim:
            raise ValueError("Invalid converted content dimension.")

        batch_size = source_content.shape[0]
        source_steps = source_content.shape[1]
        converted_steps = converted_content.shape[1]

        if source_steps == 0 or converted_steps == 0:
            raise ValueError("Content sequences cannot be empty.")

        # Align temporal dimensions if necessary.
        if source_steps != converted_steps:
            converted_content = F.interpolate(
                converted_content.transpose(1, 2),
                size=source_steps,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

        # Element-wise L1 distance.
        distance = torch.abs(
            source_content.detach() - converted_content
        )

        if lengths is None:
            return distance.mean()

        if lengths.ndim != 1 or lengths.shape[0] != batch_size:
            raise ValueError("Invalid lengths shape.")

        if torch.any(lengths <= 0) or torch.any(lengths > source_steps):
            raise ValueError("Lengths must be between 1 and source_steps.")

        lengths = lengths.to(source_content.device)

        positions = torch.arange(
            source_steps,
            device=source_content.device,
        )

        mask = positions.unsqueeze(0) < lengths.unsqueeze(1)

        mask = mask.unsqueeze(-1).to(distance.dtype)

        valid_elements = mask.sum() * self.content_dim

        return (distance * mask).sum() / valid_elements
