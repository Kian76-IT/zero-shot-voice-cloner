
import torch

from src.losses.adversarial import AdversarialLoss


def main():
    print("=" * 60)
    print("ADVERSARIAL LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = AdversarialLoss().to(device)

    real_scores = torch.randn(
        4, 1, 9, 61,
        device=device,
        requires_grad=True
    )

    fake_scores = torch.randn(
        4, 1, 9, 61,
        device=device,
        requires_grad=True
    )

    # Discriminator loss
    d_loss = criterion.discriminator_loss(
        real_scores,
        fake_scores
    )

    print("Device:", device)
    print("Real scores:", tuple(real_scores.shape))
    print("Fake scores:", tuple(fake_scores.shape))
    print("Discriminator loss:", d_loss.item())

    d_loss.backward()

    assert real_scores.grad is not None
    assert fake_scores.grad is not None
    assert torch.isfinite(real_scores.grad).all()
    assert torch.isfinite(fake_scores.grad).all()

    # Generator loss
    fake_scores_g = torch.randn(
        4, 1, 9, 61,
        device=device,
        requires_grad=True
    )

    g_loss = criterion.generator_loss(fake_scores_g)

    print("Generator loss:", g_loss.item())

    g_loss.backward()

    assert fake_scores_g.grad is not None
    assert torch.isfinite(fake_scores_g.grad).all()

    assert torch.isfinite(d_loss)
    assert torch.isfinite(g_loss)

    print("\nDISCRIMINATOR BACKWARD: PASSED")
    print("GENERATOR BACKWARD: PASSED")
    print("GRADIENT VALIDATION: PASSED")

    print("\nADVERSARIAL LOSS TEST PASSED")


if __name__ == "__main__":
    main()
