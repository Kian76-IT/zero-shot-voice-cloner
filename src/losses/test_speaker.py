
import torch

from src.losses.speaker import SpeakerConsistencyLoss


def main():
    print("=" * 60)
    print("SPEAKER CONSISTENCY LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = SpeakerConsistencyLoss().to(device)

    batch_size = 4
    embedding_dim = 512

    # Simulated target speaker embeddings.
    target_speaker = torch.randn(
        batch_size,
        embedding_dim,
        device=device,
        requires_grad=True,
    )

    # Simulated embeddings extracted from converted audio.
    converted_speaker = torch.randn(
        batch_size,
        embedding_dim,
        device=device,
        requires_grad=True,
    )

    # --------------------------------------------------
    # 1. RANDOM EMBEDDING TEST
    # --------------------------------------------------
    loss = criterion(
        converted_speaker,
        target_speaker,
    )

    print("Device:", device)
    print("Target speaker:", tuple(target_speaker.shape))
    print("Converted speaker:", tuple(converted_speaker.shape))
    print("Speaker loss:", loss.item())
    print("Loss finite:", torch.isfinite(loss).item())

    # --------------------------------------------------
    # 2. BACKWARD TEST
    # --------------------------------------------------
    loss.backward()

    assert converted_speaker.grad is not None
    assert torch.isfinite(converted_speaker.grad).all()

    # Target embedding must remain detached.
    assert target_speaker.grad is None

    print("\nGRADIENT VALIDATION")
    print("Converted speaker gradient: PASSED")
    print("Target speaker detached: PASSED")

    # --------------------------------------------------
    # 3. IDENTICAL EMBEDDING TEST
    # --------------------------------------------------
    reference = torch.randn(
        batch_size,
        embedding_dim,
        device=device,
    )

    identical_loss = criterion(
        reference,
        reference,
    )

    print("\nIDENTICAL EMBEDDING TEST")
    print("Loss:", identical_loss.item())

    assert torch.allclose(
        identical_loss,
        torch.tensor(0.0, device=device),
        atol=1e-6,
    )

    print("Identical embedding validation: PASSED")

    # --------------------------------------------------
    # 4. FINAL VALIDATION
    # --------------------------------------------------
    print("\nSPEAKER CONSISTENCY LOSS TEST PASSED")


if __name__ == "__main__":
    main()
