
import torch
import torch.nn.functional as F
import torchaudio


class VoiceConversionTrainStep:
    """
    Training callback untuk non-parallel zero-shot voice conversion.

    Trainable:
        - Generator
        - Discriminator

    Frozen:
        - HuBERT
        - XTTS Speaker Encoder (dibekukan di SpeakerConsistencyLoss)
        - HiFi-GAN (dibekukan di luar callback)

    vocoder_fn:
        Callable yang menerima mel [1, 80, T] dan mengembalikan
        waveform [1, 1, samples] atau [1, samples].
    """

    def __init__(
        self,
        speaker_sampler,
        vocoder_fn,
        hubert_model,
        content_loss,
        speaker_loss,
        adversarial_loss,
        hubert_sample_rate=16000,
        mel_sample_rate=22050,
        hop_length=256,
        max_segment_seconds=8.0,
        lambda_adv=1.0,
        lambda_content=1.0,
        lambda_speaker=1.0,
    ):
        self.speaker_sampler = speaker_sampler
        self.vocoder_fn = vocoder_fn
        self.hubert_model = hubert_model

        self.content_loss = content_loss
        self.speaker_loss = speaker_loss
        self.adversarial_loss = adversarial_loss

        self.hubert_sample_rate = hubert_sample_rate
        self.mel_sample_rate = mel_sample_rate
        self.hop_length = hop_length
        self.max_segment_frames = int(
            max_segment_seconds * self.mel_sample_rate / self.hop_length
        )       

        self.lambda_adv = lambda_adv
        self.lambda_content = lambda_content
        self.lambda_speaker = lambda_speaker

        # HuBERT frozen, tetapi tetap differentiable terhadap input.
        self.hubert_model.eval()
        for parameter in self.hubert_model.parameters():
            parameter.requires_grad = False

    @staticmethod
    def _normalize_waveform(waveform):
        """
        Normalisasi per utterance seperti preprocessing HuBERT.
        Tetap mempertahankan computational graph.
        """
        mean = waveform.mean(dim=-1, keepdim=True)
        std = waveform.std(
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-7)

        return (waveform - mean) / std

    @staticmethod
    def _ensure_waveform_shape(waveform):
        if waveform.ndim == 2:
            waveform = waveform.unsqueeze(1)

        if waveform.ndim != 3 or waveform.shape[1] != 1:
            raise ValueError(
                f"Expected waveform [B,1,T], got {waveform.shape}"
            )

        return waveform

    def _vocode_one(self, mel):
        """
        Mel input: [1, 80, T]
        Output: [1, 1, samples]
        """
        waveform = self.vocoder_fn(mel.float())
        return self._ensure_waveform_shape(waveform)

    def _extract_hubert_one(self, waveform):
        """
        Waveform input: [1, 1, samples] at 22050 Hz.
        Output: [1, T, 768].

        Tidak menggunakan torch.no_grad(), karena gradient
        harus mengalir kembali menuju Generator.
        """
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=self.mel_sample_rate,
            new_freq=self.hubert_sample_rate,
        )

        waveform = self._normalize_waveform(waveform)

        output = self.hubert_model(
            input_values=waveform.squeeze(1),
            output_hidden_states=True,
        )

        # HuBERT transformer layer 9.
        features = output.hidden_states[9]

        return features

    def _build_generated_features(
        self,
        fake_mel,
        lengths,
        source_content,
    ):
        """
        Memproses tiap utterance sesuai panjang aslinya.
        Menghindari padding waveform ikut memengaruhi loss.
        """
        generated_waveforms = []
        generated_contents = []
        speaker_losses = []

        batch_size = fake_mel.shape[0]
        max_source_steps = source_content.shape[1]

        for index in range(batch_size):
            mel_length = int(lengths[index].item())

            # Crop mel sesuai panjang utterance.
            mel_one = fake_mel[
                index:index + 1,
                :,
                :mel_length,
            ]

            # Frozen HiFi-GAN; jangan gunakan no_grad karena
            # gradient diperlukan dari waveform menuju mel.
            waveform = self._vocode_one(mel_one)

            # HuBERT content consistency.
            converted_content = self._extract_hubert_one(
                waveform
            )

            target_steps = mel_length

            converted_content = F.interpolate(
                converted_content.transpose(1, 2),
                size=target_steps,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)

            # Padding hanya setelah ekstraksi fitur.
            if target_steps < max_source_steps:
                converted_content = F.pad(
                    converted_content,
                    (0, 0, 0, max_source_steps - target_steps),
                )

            generated_contents.append(converted_content)
            generated_waveforms.append(waveform)

        generated_content = torch.cat(
            generated_contents,
            dim=0,
        )

        return generated_content, generated_waveforms
    def _crop_batch(self, content, mel, lengths):
        """
        Random crop content dan mel dengan posisi temporal sama.

        content: [B, T, 768]
        mel:     [B, 80, T]
        """

        cropped_content = []
        cropped_mel = []
        cropped_lengths = []

        for index in range(content.shape[0]):
            length = min(
                int(lengths[index].item()),
                content.shape[1],
                mel.shape[-1],
            )

            crop_length = min(
                length,
                self.max_segment_frames,
            )

            if length > crop_length:
                start = torch.randint(
                    0,
                    length - crop_length + 1,
                    (1,),
                ).item()
            else:
                start = 0

            end = start + crop_length

            cropped_content.append(
                content[index, start:end, :]
            )

            cropped_mel.append(
                mel[index, :, start:end]
            )

            cropped_lengths.append(crop_length)

        max_length = max(cropped_lengths)

        content_batch = torch.stack([
            F.pad(
                item,
                (0, 0, 0, max_length - item.shape[0]),
            )
            for item in cropped_content
        ])

        mel_batch = torch.stack([
            F.pad(
                item,
                (0, max_length - item.shape[-1]),
            )
            for item in cropped_mel
        ])

        return (
            content_batch,
            mel_batch,
            torch.tensor(
                cropped_lengths,
                device=lengths.device,
                dtype=lengths.dtype,
            ),
        )

    def __call__(self, batch, trainer):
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

        # Batasi durasi audio agar HiFi-GAN tidak OOM.
        content, real_mel, lengths = self._crop_batch(
            content,
            real_mel,
            lengths,
        )

        source_speaker_ids = batch["speaker_id"]

        # --------------------------------------------------
        # 1. Sample target speaker yang berbeda dari source.
        # --------------------------------------------------
        target_speaker, target_speaker_ids = (
            self.speaker_sampler.sample(source_speaker_ids)
        )

        target_speaker = target_speaker.to(
            device,
            dtype=torch.float32,
        )

        # --------------------------------------------------
        # 2. Update Discriminator.
        # --------------------------------------------------
        trainer.optimizer_d.zero_grad(set_to_none=True)

        with trainer.autocast_context():
            fake_mel_d = trainer.generator(
                content,
                target_speaker,
            )

            # Samakan panjang dengan real mel.
            fake_mel_d = fake_mel_d[
                :, :, :real_mel.shape[-1]
            ]

            real_scores, _ = trainer.discriminator(real_mel)

            fake_scores, _ = trainer.discriminator(
                fake_mel_d.detach()
            )

            loss_d = self.adversarial_loss.discriminator_loss(
                real_scores,
                fake_scores,
            )

        trainer.scaler.scale(loss_d).backward()
        trainer.scaler.step(trainer.optimizer_d)

        # --------------------------------------------------
        # 3. Update Generator.
        # --------------------------------------------------
        trainer.optimizer_g.zero_grad(set_to_none=True)

        # Freeze D sementara Generator dioptimasi.
        for parameter in trainer.discriminator.parameters():
            parameter.requires_grad = False

        try:
            with trainer.autocast_context():
                fake_mel = trainer.generator(
                    content,
                    target_speaker,
                )

                fake_mel = fake_mel[
                    :, :, :real_mel.shape[-1]
                ]

                fake_scores, _ = trainer.discriminator(
                    fake_mel
                )

                loss_adv = self.adversarial_loss.generator_loss(
                    fake_scores
                )

            # Vocoder dan pretrained feature extractors
            # berjalan dalam float32.
            fake_mel = fake_mel.float()

            generated_content, generated_waveforms = (
                self._build_generated_features(
                    fake_mel,
                    lengths,
                    content,
                )
            )

            loss_content = self.content_loss(
                source_content=content.float(),
                converted_content=generated_content,
                lengths=lengths,
            )

            # Speaker loss dihitung per utterance agar
            # padding tidak memengaruhi speaker embedding.
            speaker_loss_values = []

            for index, waveform in enumerate(generated_waveforms):
                loss_one = self.speaker_loss(
                    converted_waveform=waveform,
                    target_speaker=target_speaker[
                        index:index + 1
                    ],
                )

                speaker_loss_values.append(loss_one)

            loss_speaker = torch.stack(
                speaker_loss_values
            ).mean()

            # Tidak memakai paired mel reconstruction atau
            # pairwise feature matching pada dataset non-parallel.
            loss_g = (
                self.lambda_adv * loss_adv.float()
                + self.lambda_content * loss_content
                + self.lambda_speaker * loss_speaker
            )

            trainer.scaler.scale(loss_g).backward()
            trainer.scaler.step(trainer.optimizer_g)

        finally:
            for parameter in trainer.discriminator.parameters():
                parameter.requires_grad = True

        trainer.scaler.update()

        return {
            "loss_g": loss_g.detach(),
            "loss_d": loss_d.detach(),
            "loss_adv": loss_adv.detach(),
            "loss_content": loss_content.detach(),
            "loss_speaker": loss_speaker.detach(),
        }
