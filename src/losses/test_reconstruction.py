
import torch

from src.losses.reconstruction import MelReconstructionLoss


def main():
    print("=" * 60)
    print("MEL RECONSTRUCTION LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = MelReconstructionLoss().to(device)

    real_mel = torch.randn(4, 80, 500, device=device)
    fake_mel = torch.randn(
        4, 80, 500,
        device=device,
        requires_grad=True
    )

    loss = criterion(fake_mel, real_mel)

    print("Device:", device)
    print("Real mel:", tuple(real_mel.shape))
    print("Fake mel:", tuple(fake_mel.shape))
    print("Loss:", loss.item())
    print("Finite:", torch.isfinite(loss).item())

    loss.backward()

    print(
        "Gradient finite:",
        torch.isfinite(fake_mel.grad).all().item()
    )

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert fake_mel.grad is not None
    assert torch.isfinite(fake_mel.grad).all()

    print("\nMEL RECONSTRUCTION LOSS TEST PASSED")


if __name__ == "__main__":
    main()
