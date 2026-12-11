
import torch

from src.models.generator import AdaINGenerator


def main():

    print("=" * 60)
    print("ADAIN GENERATOR TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # --------------------------------------------------------
    # Initialize generator
    # --------------------------------------------------------

    generator = AdaINGenerator(
        content_dim=768,
        speaker_dim=512,
        hidden_dim=256,
        mel_dim=80,
        num_res_blocks=4,
    ).to(device)

    # --------------------------------------------------------
    # Dummy input
    # --------------------------------------------------------

    batch_size = 4
    time_steps = 500

    content = torch.randn(
        batch_size,
        time_steps,
        768,
        device=device,
    )

    speaker = torch.randn(
        batch_size,
        512,
        device=device,
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    generator.eval()

    with torch.no_grad():

        generated_mel = generator(
            content,
            speaker,
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\nINPUT")
    print(f"Content shape : {content.shape}")
    print(f"Speaker shape : {speaker.shape}")

    print("\nOUTPUT")
    print(f"Mel shape     : {generated_mel.shape}")
    print(f"Mel dtype     : {generated_mel.dtype}")
    print(f"Mel finite    : {torch.isfinite(generated_mel).all().item()}")

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------

    total_params = sum(
        parameter.numel()
        for parameter in generator.parameters()
    )

    trainable_params = sum(
        parameter.numel()
        for parameter in generator.parameters()
        if parameter.requires_grad
    )

    print("\nMODEL PARAMETERS")
    print(f"Total parameters     : {total_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")

    # --------------------------------------------------------
    # Assertions
    # --------------------------------------------------------

    assert generated_mel.shape == (
        batch_size,
        80,
        time_steps,
    )

    assert torch.isfinite(generated_mel).all()

    print("\n" + "=" * 60)
    print("ADAIN GENERATOR TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
