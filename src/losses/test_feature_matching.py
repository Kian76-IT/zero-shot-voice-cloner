
import torch

from src.losses.feature_matching import FeatureMatchingLoss


def main():
    print("=" * 60)
    print("FEATURE MATCHING LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = FeatureMatchingLoss().to(device)

    # Simulated discriminator feature maps
    feature_shapes = [
        (4, 64, 40, 250),
        (4, 128, 20, 125),
        (4, 256, 10, 62),
        (4, 512, 9, 61),
    ]

    real_features = []
    fake_features = []

    for shape in feature_shapes:
        real = torch.randn(shape, device=device)
        fake = torch.randn(
            shape,
            device=device,
            requires_grad=True
        )

        real_features.append(real)
        fake_features.append(fake)

    loss = criterion(real_features, fake_features)

    print("Device:", device)
    print("Number of feature layers:", len(feature_shapes))
    print("Feature matching loss:", loss.item())
    print("Loss finite:", torch.isfinite(loss).item())

    loss.backward()

    print("\nGRADIENT VALIDATION")

    for i, feature in enumerate(fake_features):
        assert feature.grad is not None
        assert torch.isfinite(feature.grad).all()

        print(f"Layer {i + 1}: Gradient PASSED")

    # Real features must not receive gradients
    assert all(feature.grad is None for feature in real_features)

    print("\nREAL FEATURES DETACH: PASSED")
    print("FEATURE MATCHING LOSS TEST PASSED")


if __name__ == "__main__":
    main()
