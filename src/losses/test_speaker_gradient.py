
# src/losses/test_speaker_gradient.py

import torch
from TTS.api import TTS as CoquiTTS

from src.dataset.dataloader import create_dataloader
from src.losses.speaker import SpeakerConsistencyLoss


def main():
    print("=" * 65)
    print("FINAL XTTS SPEAKER LOSS GRADIENT TEST")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------------------------------------------------------
    # 1. Load pretrained XTTS-v2
    # ---------------------------------------------------------
    print("\n[1/5] Loading pretrained XTTS-v2...")

    xtts = CoquiTTS(
        model_name="tts_models/multilingual/multi-dataset/xtts_v2",
        progress_bar=False,
        gpu=False,
    )

    xtts_model = xtts.synthesizer.tts_model

    # XTTS ResNet speaker encoder
    speaker_encoder = xtts_model.hifigan_decoder.speaker_encoder
    speaker_encoder = speaker_encoder.to(device)
    speaker_encoder.eval()

    # Freeze all XTTS parameters
    for parameter in speaker_encoder.parameters():
        parameter.requires_grad_(False)

    trainable = sum(
        p.numel() for p in speaker_encoder.parameters()
        if p.requires_grad
    )

    print("XTTS Speaker Encoder loaded.")
    print(f"Trainable XTTS parameters: {trainable}")

    assert trainable == 0, "XTTS encoder must be frozen."

    # ---------------------------------------------------------
    # 2. Load a real target speaker embedding from dataset
    # ---------------------------------------------------------
    print("\n[2/5] Loading target speaker embedding...")

    loader = create_dataloader(
        split="train",
        batch_size=2,
        num_workers=0,
        shuffle=False,
    )

    batch = next(iter(loader))
    target_speaker = batch["speaker"].to(device).float()

    print(f"Target speaker shape: {tuple(target_speaker.shape)}")

    assert target_speaker.ndim == 2
    assert target_speaker.shape[1] == 512

    # ---------------------------------------------------------
    # 3. Initialize the revised speaker loss
    # ---------------------------------------------------------
    print("\n[3/5] Initializing SpeakerConsistencyLoss...")

    speaker_loss_fn = SpeakerConsistencyLoss(
        speaker_encoder=speaker_encoder,
        source_sample_rate=22050,
        encoder_sample_rate=16000,
    ).to(device)

    print("Speaker loss initialized.")

    # ---------------------------------------------------------
    # 4. Create differentiable waveform
    # ---------------------------------------------------------
    print("\n[4/5] Creating test waveform...")

    batch_size = target_speaker.shape[0]
    duration_seconds = 3
    sample_rate = 22050

    # Simulates a waveform produced by a differentiable generator
    waveform = torch.randn(
        batch_size,
        1,
        duration_seconds * sample_rate,
        device=device,
        dtype=torch.float32,
    )

    # Simulate a bounded audio signal
    waveform = torch.tanh(waveform * 0.3)
    waveform.requires_grad_(True)

    print(f"Waveform shape: {tuple(waveform.shape)}")
    print(f"Waveform requires_grad: {waveform.requires_grad}")

    # ---------------------------------------------------------
    # 5. Forward + backward
    # ---------------------------------------------------------
    print("\n[5/5] Running speaker loss forward...")

    # IMPORTANT:
    # Do not wrap this operation in torch.no_grad().
    loss = speaker_loss_fn(
        waveform,
        target_speaker,
    )

    print(f"Speaker loss: {loss.item():.6f}")

    assert torch.isfinite(loss), "Loss contains NaN or Inf."

    print("\nRunning backward()...")
    loss.backward()

    # ---------------------------------------------------------
    # Gradient verification
    # ---------------------------------------------------------
    print("\n" + "=" * 65)
    print("GRADIENT VERIFICATION")
    print("=" * 65)

    waveform_grad = waveform.grad

    assert waveform_grad is not None, (
        "FAILED: No gradient reached waveform."
    )

    assert torch.isfinite(waveform_grad).all(), (
        "FAILED: Waveform gradient contains NaN or Inf."
    )

    grad_abs_sum = waveform_grad.abs().sum().item()
    grad_mean = waveform_grad.abs().mean().item()
    grad_max = waveform_grad.abs().max().item()

    print(f"Waveform gradient exists : {waveform_grad is not None}")
    print(f"Gradient absolute sum    : {grad_abs_sum:.10f}")
    print(f"Gradient absolute mean   : {grad_mean:.10e}")
    print(f"Gradient maximum         : {grad_max:.10e}")

    assert grad_abs_sum > 0, (
        "FAILED: Waveform gradient is zero."
    )

    # Verify XTTS encoder remains frozen
    xtts_gradients = [
        p.grad for p in speaker_encoder.parameters()
        if p.grad is not None
    ]

    assert len(xtts_gradients) == 0, (
        "FAILED: XTTS encoder unexpectedly received parameter gradients."
    )

    print("\nXTTS parameter gradients : None (correct)")
    print("Waveform gradients       : Non-zero (correct)")

    print("\n" + "=" * 65)
    print("FINAL RESULT: ALL TESTS PASSED")
    print("Speaker loss is differentiable through the waveform.")
    print("XTTS speaker encoder remains frozen.")
    print("READY FOR TRAINING IMPLEMENTATION.")
    print("=" * 65)


if __name__ == "__main__":
    main()
