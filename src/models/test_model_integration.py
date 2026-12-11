
import torch
import torch.nn as nn

from src.models.generator import AdaINGenerator
from src.models.discriminator import PatchGANDiscriminator


def main():
    print("=" * 60)
    print("MODEL INTEGRATION TEST")
    print("=" * 60)

    # --------------------------------------------------
    # 1. DEVICE
    # --------------------------------------------------
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --------------------------------------------------
    # 2. INITIALIZE MODELS
    # --------------------------------------------------
    generator = AdaINGenerator(
        content_dim=768,
        speaker_dim=512,
        mel_dim=80,
    ).to(device)

    discriminator = PatchGANDiscriminator(
        mel_dim=80,
        base_channels=64,
    ).to(device)

    print("\nMODELS INITIALIZED")
    print(f"Generator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")

    # --------------------------------------------------
    # 3. CREATE DUMMY INPUTS
    # --------------------------------------------------
    batch_size = 4
    time_steps = 500

    content = torch.randn(
        batch_size, time_steps, 768,
        device=device
    )

    speaker = torch.randn(
        batch_size, 512,
        device=device
    )

    real_mel = torch.randn(
        batch_size, 80, time_steps,
        device=device
    )

    print("\nINPUT")
    print("Content:", tuple(content.shape))
    print("Speaker:", tuple(speaker.shape))
    print("Real mel:", tuple(real_mel.shape))

    # --------------------------------------------------
    # 4. GENERATOR FORWARD
    # --------------------------------------------------
    generator.train()
    discriminator.train()

    fake_mel = generator(content, speaker)

    print("\nGENERATOR OUTPUT")
    print("Fake mel:", tuple(fake_mel.shape))
    print("Finite:", torch.isfinite(fake_mel).all().item())

    assert fake_mel.shape == real_mel.shape
    assert torch.isfinite(fake_mel).all()

    # --------------------------------------------------
    # 5. DISCRIMINATOR FORWARD
    # --------------------------------------------------
    real_scores, real_features = discriminator(real_mel)

    fake_scores, fake_features = discriminator(fake_mel.detach())

    print("\nDISCRIMINATOR OUTPUT")
    print("Real scores:", tuple(real_scores.shape))
    print("Fake scores:", tuple(fake_scores.shape))

    assert real_scores.shape == fake_scores.shape
    assert torch.isfinite(real_scores).all()
    assert torch.isfinite(fake_scores).all()

    # --------------------------------------------------
    # 6. DISCRIMINATOR BACKWARD TEST
    # Hinge loss: D(real) should be high,
    # D(fake) should be low.
    # --------------------------------------------------
    d_loss_real = torch.relu(1.0 - real_scores).mean()
    d_loss_fake = torch.relu(1.0 + fake_scores).mean()

    d_loss = d_loss_real + d_loss_fake

    discriminator.zero_grad(set_to_none=True)
    generator.zero_grad(set_to_none=True)

    d_loss.backward()

    d_gradients = [
        p.grad for p in discriminator.parameters()
        if p.grad is not None
    ]

    assert len(d_gradients) > 0
    assert all(torch.isfinite(g).all() for g in d_gradients)

    print("\nDISCRIMINATOR BACKWARD")
    print(f"D loss: {d_loss.item():.6f}")
    print(f"Parameters with gradients: {len(d_gradients)}")

    # --------------------------------------------------
    # 7. GENERATOR BACKWARD TEST
    # Freeze discriminator parameters temporarily.
    # Gradients must still flow through D to fake_mel.
    # --------------------------------------------------
    discriminator.zero_grad(set_to_none=True)
    generator.zero_grad(set_to_none=True)

    for parameter in discriminator.parameters():
        parameter.requires_grad_(False)

    generated_scores, _ = discriminator(fake_mel)

    g_loss = -generated_scores.mean()

    g_loss.backward()

    for parameter in discriminator.parameters():
        parameter.requires_grad_(True)

    g_gradients = [
        p.grad for p in generator.parameters()
        if p.grad is not None
    ]

    assert len(g_gradients) > 0
    assert all(torch.isfinite(g).all() for g in g_gradients)

    print("\nGENERATOR BACKWARD")
    print(f"G loss: {g_loss.item():.6f}")
    print(f"Parameters with gradients: {len(g_gradients)}")

    # --------------------------------------------------
    # 8. FINAL VALIDATION
    # --------------------------------------------------
    print("\n" + "=" * 60)
    print("INTEGRATION VALIDATION")
    print("=" * 60)

    print("Generator forward: PASSED")
    print("Discriminator forward: PASSED")
    print("Discriminator backward: PASSED")
    print("Generator backward: PASSED")
    print("Gradient finite check: PASSED")

    print("\nMODEL INTEGRATION TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
