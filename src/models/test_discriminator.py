
import torch

from src.models.discriminator import PatchGANDiscriminator


def main():

    print("=" * 60)
    print("PATCHGAN DISCRIMINATOR TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    discriminator = PatchGANDiscriminator(
        mel_dim=80,
        base_channels=64,
    ).to(device)

    batch_size = 4
    time_steps = 500

    mel = torch.randn(
        batch_size,
        80,
        time_steps,
        device=device,
    )

    discriminator.eval()

    with torch.no_grad():

        patch_scores, features = discriminator(mel)

    print("\nINPUT")
    print(f"Mel shape: {mel.shape}")

    print("\nFEATURE MAPS")

    for index, feature in enumerate(features):
        print(
            f"Layer {index + 1}: "
            f"{tuple(feature.shape)}"
        )

    print("\nOUTPUT")
    print(f"Patch scores: {patch_scores.shape}")
    print(
        "Finite:",
        torch.isfinite(patch_scores).all().item()
    )

    total_params = sum(
        p.numel()
        for p in discriminator.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in discriminator.parameters()
        if p.requires_grad
    )

    print("\nMODEL PARAMETERS")
    print(f"Total: {total_params:,}")
    print(f"Trainable: {trainable_params:,}")

    assert patch_scores.ndim == 4
    assert patch_scores.shape[0] == batch_size
    assert patch_scores.shape[1] == 1
    assert torch.isfinite(patch_scores).all()

    print("\n" + "=" * 60)
    print("PATCHGAN DISCRIMINATOR TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
