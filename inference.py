"""
Zero-Shot Voice Conversion Inference
====================================

Run from the repository root:
    .venv/bin/python inference.py

Expected files:
    best.pt
    hifigan_libritts/
    inference/source.wav
    inference/speaker_embedding.npy

Output:
    inference/converted.wav
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speechbrain.inference.vocoders import HIFIGAN

from src.models.generator import AdaINGenerator
from src.preprocessing.audio import load_audio
from src.preprocessing.hubert import HubertContentExtractor
from src.preprocessing.mel import extract_mel
from src.preprocessing.pipeline import PreprocessingPipeline


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run zero-shot voice conversion using a trained checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "best.pt",
        help="Path to model checkpoint (default: best.pt).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "inference" / "source.wav",
        help="Source speech WAV.",
    )
    parser.add_argument(
        "--speaker-embedding",
        type=Path,
        default=PROJECT_ROOT / "inference" / "speaker_embedding.npy",
        help="Target speaker embedding extracted by XTTS-v2.",
    )
    parser.add_argument(
        "--vocoder-dir",
        type=Path,
        default=PROJECT_ROOT / "hifigan_libritts",
        help="SpeechBrain HiFi-GAN directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "inference" / "converted.wav",
        help="Output WAV path.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu.",
    )
    return parser.parse_args()


def validate_inputs(args):
    required = {
        "checkpoint": args.checkpoint,
        "source audio": args.source,
        "speaker embedding": args.speaker_embedding,
        "HiFi-GAN directory": args.vocoder_dir,
    }

    for label, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"{label} tidak ditemukan: {path}")

    for filename in ("hyperparams.yaml", "generator.ckpt"):
        path = args.vocoder_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"File HiFi-GAN tidak ditemukan: {path}")


def load_conversion_model(checkpoint_path: Path, device: torch.device):
    print("\n[1/5] Memuat generator...")
    model = AdaINGenerator(
        content_dim=768,
        speaker_dim=512,
        hidden_dim=256,
        mel_dim=80,
        num_res_blocks=4,
    ).to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    if not isinstance(checkpoint, dict) or "generator" not in checkpoint:
        raise KeyError(
            "Checkpoint harus berupa dictionary yang memiliki key 'generator'."
        )

    model.load_state_dict(checkpoint["generator"], strict=True)
    model.eval()

    print(f"Checkpoint : {checkpoint_path}")
    if "epoch" in checkpoint:
        print(f"Epoch      : {checkpoint['epoch']}")
    if "global_step" in checkpoint:
        print(f"Global step: {checkpoint['global_step']}")

    return model


def load_vocoder(vocoder_dir: Path, device: torch.device):
    print("\n[2/5] Memuat HiFi-GAN...")
    vocoder = HIFIGAN.from_hparams(
        source=str(vocoder_dir),
        savedir=str(vocoder_dir),
        run_opts={"device": str(device)},
    )
    vocoder.eval()

    generator = vocoder.mods.generator.to(device)
    generator.eval()

    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    return generator


def extract_source_features(source_path: Path, device: torch.device):
    print("\n[3/5] Mengekstrak fitur source audio...")

    # Same audio and mel preprocessing used by the training pipeline.
    waveform, sample_rate = load_audio(source_path)

    if sample_rate != 22050:
        raise ValueError(
            f"Training pipeline mengharapkan 22050 Hz, tetapi mendapat {sample_rate} Hz."
        )

    mel = extract_mel(
        waveform=waveform,
        sample_rate=sample_rate,
    )

    # HuBERT receives audio resampled to 16 kHz, matching the training pipeline.
    hubert = HubertContentExtractor(
        model_name="facebook/hubert-base-ls960",
        layer=9,
        device=str(device),
    )
    hubert_waveform = hubert.load_audio(source_path)
    content = hubert.extract(hubert_waveform)

    # Match HuBERT frame count to the source mel frame count exactly as training.
    content = PreprocessingPipeline.align_content(
        content=content,
        target_frames=mel.shape[1],
    )

    print(f"Source waveform : {waveform.shape}, {sample_rate} Hz")
    print(f"Source mel      : {mel.shape}")
    print(f"Aligned content : {content.shape}")

    return content, mel, sample_rate


def load_speaker_embedding(path: Path, device: torch.device):
    print("\n[4/5] Memuat target speaker embedding...")
    speaker = np.load(path).astype(np.float32)

    if speaker.shape != (512,):
        raise ValueError(
            f"Speaker embedding harus memiliki shape (512,), mendapat {speaker.shape}."
        )
    if not np.isfinite(speaker).all():
        raise ValueError("Speaker embedding mengandung NaN atau Inf.")

    speaker_tensor = torch.from_numpy(speaker).unsqueeze(0).to(device)
    print(f"Speaker embedding: {tuple(speaker_tensor.shape)}")
    return speaker_tensor


@torch.inference_mode()
def run_inference(
    model,
    vocoder_generator,
    content: np.ndarray,
    speaker: torch.Tensor,
    output_path: Path,
    sample_rate: int,
    device: torch.device,
):
    print("\n[5/5] Menjalankan voice conversion...")

    content_tensor = torch.from_numpy(
        np.ascontiguousarray(content, dtype=np.float32)
    ).unsqueeze(0).to(device)

    # Generator output: [B, 80, T].
    generated_mel = model(content_tensor, speaker)

    if generated_mel.ndim != 3 or generated_mel.shape[1] != 80:
        raise RuntimeError(
            f"Unexpected generated mel shape: {tuple(generated_mel.shape)}"
        )

    if not torch.isfinite(generated_mel).all():
        raise RuntimeError("Generated mel mengandung NaN atau Inf.")

    # Training calls the SpeechBrain HiFi-GAN generator directly with [1, 80, T].
    generated_waveform = vocoder_generator(generated_mel.float())

    # Normalize output shape to a one-dimensional waveform for soundfile.
    generated_waveform = generated_waveform.detach().float().cpu().squeeze().numpy()

    if generated_waveform.ndim != 1:
        raise RuntimeError(
            f"Unexpected waveform shape after squeeze: {generated_waveform.shape}"
        )
    if generated_waveform.size == 0:
        raise RuntimeError("HiFi-GAN menghasilkan audio kosong.")
    if not np.isfinite(generated_waveform).all():
        raise RuntimeError("Generated waveform mengandung NaN atau Inf.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        output_path,
        generated_waveform.astype(np.float32),
        sample_rate,
        subtype="PCM_16",
    )

    duration = generated_waveform.size / sample_rate
    peak = float(np.max(np.abs(generated_waveform)))

    print("\n========== INFERENCE SELESAI ==========")
    print(f"Output   : {output_path}")
    print(f"Duration : {duration:.2f} detik")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Peak     : {peak:.4f}")
    print(f"Mel shape: {tuple(generated_mel.shape)}")


def main():
    args = parse_args()
    device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta tetapi tidak tersedia.")

    validate_inputs(args)

    print("=" * 60)
    print("ZERO-SHOT VOICE CONVERSION")
    print("=" * 60)
    print(f"Device: {device}")

    model = load_conversion_model(args.checkpoint, device)
    vocoder_generator = load_vocoder(args.vocoder_dir, device)

    content, _source_mel, sample_rate = extract_source_features(
        args.source,
        device,
    )
    speaker = load_speaker_embedding(args.speaker_embedding, device)

    run_inference(
        model=model,
        vocoder_generator=vocoder_generator,
        content=content,
        speaker=speaker,
        output_path=args.output,
        sample_rate=sample_rate,
        device=device,
    )


if __name__ == "__main__":
    main()
