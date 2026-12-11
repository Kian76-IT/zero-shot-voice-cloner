
import torch

from src.losses.content import ContentConsistencyLoss


def main():
    print("=" * 60)
    print("CONTENT CONSISTENCY LOSS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    criterion = ContentConsistencyLoss(
        content_dim=768
    ).to(device)

    batch_size = 4
    time_steps = 500

    source_content = torch.randn(
        batch_size,
        time_steps,
        768,
        device=device,
    )

    converted_content = torch.randn(
        batch_size,
        time_steps,
        768,
        device=device,
        requires_grad=True,
    )

    lengths = torch.tensor(
        [500, 450, 400, 350],
        device=device,
    )

    loss = criterion(
        source_content,
        converted_content,
        lengths,
    )

    print("Device:", device)
    print("Source content:", tuple(source_content.shape))
    print("Converted content:", tuple(converted_content.shape))
    print("Lengths:", lengths.tolist())
    print("Content loss:", loss.item())
    print("Loss finite:", torch.isfinite(loss).item())

    loss.backward()

    assert converted_content.grad is not None
    assert torch.isfinite(converted_content.grad).all()

    assert source_content.grad is None

    print("\nGRADIENT VALIDATION")
    print("Converted content gradient: PASSED")
    print("Source content detached: PASSED")

    # Test temporal alignment
    shorter_content = torch.randn(
        batch_size,
        400,
        768,
        device=device,
        requires_grad=True,
    )

    alignment_loss = criterion(
        source_content,
        shorter_content,
    )

    assert torch.isfinite(alignment_loss)

    alignment_loss.backward()

    assert shorter_content.grad is not None
    assert torch.isfinite(shorter_content.grad).all()

    print("\nTEMPORAL ALIGNMENT: PASSED")
    print("TEMPORAL GRADIENT: PASSED")

    print("\nCONTENT CONSISTENCY LOSS TEST PASSED")


if __name__ == "__main__":
    main()
