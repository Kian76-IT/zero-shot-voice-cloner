
import argparse
import gc
from pathlib import Path
from itertools import islice

import torch
from torch.utils.data import DataLoader
from transformers import HubertModel

try:
    from speechbrain.inference.vocoders import HIFIGAN
except ImportError:
    from speechbrain.pretrained import HIFIGAN

from TTS.api import TTS as CoquiTTS

from src.dataset.dataloader import create_dataloader
from src.models.generator import AdaINGenerator
from src.models.discriminator import PatchGANDiscriminator

from src.losses.content import ContentConsistencyLoss
from src.losses.speaker import SpeakerConsistencyLoss
from src.losses.adversarial import AdversarialLoss

from src.training.trainer import Trainer
from src.training.train_step import VoiceConversionTrainStep
from src.training.speaker_sampler import TargetSpeakerSampler


# ============================================================
# CONFIGURATION
# ============================================================

HUBERT_MODEL = "facebook/hubert-base-ls960"

XTTS_MODEL = (
    "tts_models/multilingual/multi-dataset/xtts_v2"
)

VOCODER_DIR = Path("pretrained/hifigan_libritts")

CHECKPOINT_DIR = Path("checkpoints/voice_conversion")

SAMPLE_RATE = 22050
HUBERT_SAMPLE_RATE = 16000

# SpeechBrain HiFi-GAN menggunakan hop length 256.
HOP_LENGTH = 256

LEARNING_RATE_G = 2e-4
LEARNING_RATE_D = 2e-4

WEIGHT_DECAY = 1e-5


# ============================================================
# LOAD HUBERT
# ============================================================

def load_hubert(device):

    print("\n[1/4] Loading HuBERT...")

    model = HubertModel.from_pretrained(
        HUBERT_MODEL
    )

    model = model.to(device)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    print("HuBERT loaded.")
    print("Selected hidden layer: 9")
    print("Trainable parameters: 0")

    return model


# ============================================================
# LOAD XTTS SPEAKER ENCODER
# ============================================================

def load_xtts_speaker_encoder(device):

    print("\n[2/4] Loading XTTS-v2...")

    xtts = CoquiTTS(
        model_name=XTTS_MODEL,
        progress_bar=False,
        gpu=False,
    )

    speaker_encoder = (
        xtts.synthesizer
        .tts_model
        .hifigan_decoder
        .speaker_encoder
    )

    speaker_encoder = speaker_encoder.to(device)
    speaker_encoder.eval()

    for parameter in speaker_encoder.parameters():
        parameter.requires_grad_(False)

    trainable = sum(
        p.numel()
        for p in speaker_encoder.parameters()
        if p.requires_grad
    )

    assert trainable == 0

    print("XTTS Speaker Encoder loaded.")
    print(f"Trainable parameters: {trainable}")

    # Keep only the speaker encoder reference.
    del xtts
    gc.collect()

    return speaker_encoder


# ============================================================
# LOAD HIFIGAN
# ============================================================


def load_vocoder(device):
    print("\n[3/4] Loading SpeechBrain HiFi-GAN...")

    try:
        from speechbrain.inference.vocoders import HIFIGAN
    except ImportError:
        from speechbrain.pretrained import HIFIGAN

    vocoder_dir = Path("pretrained/hifigan_libritts")

    vocoder = HIFIGAN.from_hparams(
        source=str(vocoder_dir),
        savedir=str(vocoder_dir),
    )

    # SpeechBrain menyimpan generator di dalam ModuleDict mods.
    generator = vocoder.mods.generator.to(device)
    generator.eval()

    # Bekukan parameter, tetapi jangan gunakan torch.no_grad()
    # saat generator dipakai dalam training.
    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    def vocoder_generator(mel):
        return generator(mel)

    print("HiFi-GAN loaded.")
    print(f"Generator device: {next(generator.parameters()).device}")
    print(f"Trainable parameters: {sum(p.numel() for p in generator.parameters() if p.requires_grad)}")

    return vocoder, vocoder_generator


# ============================================================
# VOCODER FUNCTION
# ============================================================

def create_vocoder_function(vocoder_generator):

    def vocoder_fn(mel):

        # Keep gradient through the frozen vocoder.
        return vocoder_generator(mel)

    return vocoder_fn


# ============================================================
# LOAD DATA
# ============================================================

def load_datasets(batch_size, num_workers):

    print("\n[4/4] Loading datasets...")

    train_loader = create_dataloader(
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
    )

    val_loader = create_dataloader(
        split="dev",
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
    )

    print(f"Train records : {len(train_loader.dataset)}")
    print(f"Train batches : {len(train_loader)}")
    print(f"Validation    : {len(val_loader.dataset)}")
    print(f"Val batches   : {len(val_loader)}")

    return train_loader, val_loader


# ============================================================
# VALIDATION STEP
# ============================================================

def create_validation_step(train_step):

    def validation_step(batch, trainer):

        device = trainer.device

        content = batch["content"].to(
            device,
            non_blocking=True,
        )

        real_mel = batch["mel"].to(
            device,
            non_blocking=True,
        )

        lengths = batch["lengths"].to(device)

        source_speaker_ids = batch["speaker_id"]

        target_speaker, target_ids = (
            train_step.speaker_sampler.sample(
                source_speaker_ids
            )
        )

        target_speaker = target_speaker.to(
            device,
            dtype=torch.float32,
        )

        # Generator.
        with trainer.autocast_context():

            fake_mel = trainer.generator(
                content,
                target_speaker,
            )

            fake_mel = fake_mel[
                :, :, :real_mel.shape[-1]
            ]

            real_scores, _ = trainer.discriminator(
                real_mel
            )

            fake_scores, _ = trainer.discriminator(
                fake_mel
            )

            loss_d = train_step.adversarial_loss.discriminator_loss(
                real_scores,
                fake_scores,
            )

            loss_adv = train_step.adversarial_loss.generator_loss(
                fake_scores
            )

        # Frozen pretrained models.
        fake_mel = fake_mel.float()

        generated_content, generated_waveforms = (
            train_step._build_generated_features(
                fake_mel,
                lengths,
                content,
            )
        )

        loss_content = train_step.content_loss(
            source_content=content.float(),
            converted_content=generated_content,
            lengths=lengths,
        )

        speaker_losses = []

        for index, waveform in enumerate(generated_waveforms):

            loss_one = train_step.speaker_loss(
                converted_waveform=waveform,
                target_speaker=target_speaker[
                    index:index + 1
                ],
            )

            speaker_losses.append(loss_one)

        loss_speaker = torch.stack(
            speaker_losses
        ).mean()

        val_loss = (
            train_step.lambda_adv * loss_adv.float()
            + train_step.lambda_content * loss_content
            + train_step.lambda_speaker * loss_speaker
        )

        return {
            "val_loss": val_loss,
            "val_adv": loss_adv,
            "val_content": loss_content,
            "val_speaker": loss_speaker,
            "val_d": loss_d,
        }

    return validation_step


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--no-amp",
        action="store_true",
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )
    parser.add_argument(
    "--resume",
    type=str,
    default=None,
    help="Path to checkpoint for resuming training.",
    )   
    args = parser.parse_args()

    torch.manual_seed(42)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("ZERO-SHOT VOICE CONVERSION TRAINING")
    print("=" * 65)

    print(f"Device      : {device}")
    print(f"Batch size  : {args.batch_size}")
    print(f"AMP         : {not args.no_amp}")
    print(f"Epochs      : {args.epochs}")
    print(f"Smoke test  : {args.smoke_test}")

    # --------------------------------------------------------
    # 1. Dataset
    # --------------------------------------------------------

    train_loader, val_loader = load_datasets(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # --------------------------------------------------------
    # 2. Target speaker sampler
    # --------------------------------------------------------

    speaker_sampler = TargetSpeakerSampler(
        dataset=train_loader.dataset,
        seed=42,
    )

    # --------------------------------------------------------
    # 3. Trainable models
    # --------------------------------------------------------

    print("\nInitializing Generator and Discriminator...")

    generator = AdaINGenerator(
        content_dim=768,
        speaker_dim=512,
        hidden_dim=256,
        mel_dim=80,
        num_res_blocks=4,
    )

    discriminator = PatchGANDiscriminator(
        mel_dim=80,
        base_channels=64,
    )

    generator = generator.to(device)
    discriminator = discriminator.to(device)

    print("Generator parameters:",
          sum(p.numel() for p in generator.parameters()))

    print("Discriminator parameters:",
          sum(p.numel() for p in discriminator.parameters()))

    # --------------------------------------------------------
    # 4. Pretrained models
    # --------------------------------------------------------

    hubert = load_hubert(device)

    speaker_encoder = load_xtts_speaker_encoder(device)

    vocoder, vocoder_generator = load_vocoder(device)

    vocoder_fn = create_vocoder_function(
        vocoder_generator
    )

    # --------------------------------------------------------
    # 5. Loss functions
    # --------------------------------------------------------

    content_loss = ContentConsistencyLoss(
        content_dim=768,
    ).to(device)

    speaker_loss = SpeakerConsistencyLoss(
        speaker_encoder=speaker_encoder,
        source_sample_rate=SAMPLE_RATE,
        encoder_sample_rate=HUBERT_SAMPLE_RATE,
    ).to(device)

    adversarial_loss = AdversarialLoss()

    # --------------------------------------------------------
    # 6. Optimizers
    # --------------------------------------------------------

    optimizer_g = torch.optim.AdamW(
        generator.parameters(),
        lr=LEARNING_RATE_G,
        betas=(0.8, 0.99),
        weight_decay=WEIGHT_DECAY,
    )

    optimizer_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=LEARNING_RATE_D,
        betas=(0.8, 0.99),
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------------
    # 7. Training callback
    # --------------------------------------------------------

    train_step = VoiceConversionTrainStep(
        speaker_sampler=speaker_sampler,
        vocoder_fn=vocoder_fn,
        hubert_model=hubert,
        content_loss=content_loss,
        speaker_loss=speaker_loss,
        adversarial_loss=adversarial_loss,
        hubert_sample_rate=HUBERT_SAMPLE_RATE,
        mel_sample_rate=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        lambda_adv=1.0,
        lambda_content=1.0,
        lambda_speaker=1.0,
    )

    validation_step = create_validation_step(
        train_step
    )

    # --------------------------------------------------------
    # 8. Smoke test: one real training batch
    # --------------------------------------------------------

    if args.smoke_test:

        print("\nSMOKE TEST MODE: ONE REAL TRAINING BATCH")

        train_loader = list(
            islice(iter(train_loader), 1)
        )

        val_loader = list(
            islice(iter(val_loader), 1)
        )

        if not train_loader or not val_loader:
            raise RuntimeError(
                "Train or validation loader is empty."
            )

        checkpoint_dir = (
            CHECKPOINT_DIR / "smoke_test"
        )

        epochs = 1

    else:

        checkpoint_dir = CHECKPOINT_DIR
        epochs = args.epochs

    # --------------------------------------------------------
    # 9. Trainer
    # --------------------------------------------------------

    trainer = Trainer(
        generator=generator,
        discriminator=discriminator,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        use_amp=not args.no_amp,
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_interval=1,
    )

# --------------------------------------------------------
# Resume training
# --------------------------------------------------------

    if args.resume:

        if args.smoke_test:
            raise ValueError(
                "--resume cannot be combined with --smoke-test."
            )

        print("\nResuming training from checkpoint...")

        trainer.resume(args.resume)

        if trainer.start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch "
                f"{trainer.start_epoch - 1}, but target epochs "
                f"is only {args.epochs}."
            )

    # --------------------------------------------------------
    # 10. Run training
    # --------------------------------------------------------

    trainer.fit(
        train_step_fn=train_step,
        validation_step_fn=validation_step,
        epochs=epochs,
    )

    print("\n" + "=" * 65)
    print("TRAINING PIPELINE FINISHED")
    print("=" * 65)

    print(f"Checkpoint directory: {checkpoint_dir}")

    if torch.cuda.is_available():
        print(
            "Peak CUDA memory:",
            round(
                torch.cuda.max_memory_allocated() / 1024**3,
                2,
            ),
            "GB",
        )


if __name__ == "__main__":
    main()
