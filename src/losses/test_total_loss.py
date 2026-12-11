
import torch

from src.losses.total_loss import GeneratorTotalLoss


def main():

    print("=" * 60)
    print("GENERATOR TOTAL LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = GeneratorTotalLoss().to(device)

    # Simulated individual losses.
    mel_loss = torch.tensor(
        1.2, device=device, requires_grad=True
    )

    adversarial_loss = torch.tensor(
        0.4, device=device, requires_grad=True
    )

    feature_matching_loss = torch.tensor(
        0.8, device=device, requires_grad=True
    )

    content_loss = torch.tensor(
        0.5, device=device, requires_grad=True
    )

    speaker_loss = torch.tensor(
        0.3, device=device, requires_grad=True
    )

    # --------------------------------------------------
    # 1. FULL LOSS INTEGRATION
    # --------------------------------------------------
    losses = criterion(
        mel_loss=mel_loss,
        adversarial_loss=adversarial_loss,
        feature_matching_loss=feature_matching_loss,
        content_loss=content_loss,
        speaker_loss=speaker_loss,
    )

    print("Device:", device)
    print("\nIndividual losses:")

    for name, value in losses.items():
        print(f"{name:20s}: {value.item():.6f}")

    assert torch.isfinite(losses["total"])

    # --------------------------------------------------
    # 2. BACKWARD TEST
    # --------------------------------------------------
    losses["total"].backward()

    individual_losses = [
        mel_loss,
        adversarial_loss,
        feature_matching_loss,
        content_loss,
        speaker_loss,
    ]

    for loss in individual_losses:
        assert loss.grad is not None
        assert torch.isfinite(loss.grad).all()

    print("\nGradient validation: PASSED")

    # --------------------------------------------------
    # 3. OPTIONAL LOSS TEST
    # --------------------------------------------------
    optional_losses = criterion(
        mel_loss=torch.tensor(1.0, device=device),
        adversarial_loss=torch.tensor(0.5, device=device),
        feature_matching_loss=torch.tensor(0.2, device=device),
    )

    assert "content" not in optional_losses
    assert "speaker" not in optional_losses

    print("Optional loss validation: PASSED")

    # --------------------------------------------------
    # 4. FINAL
    # --------------------------------------------------
    print("\nGENERATOR TOTAL LOSS TEST PASSED")


if __name__ == "__main__":
    main()
