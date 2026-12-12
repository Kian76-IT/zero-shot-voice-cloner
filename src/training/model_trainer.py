
import os
import torch
from torch.cuda.amp import autocast, GradScaler

from src.training.checkpoint import CheckpointManager


class Trainer:

    def __init__(
        self,
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        train_loader,
        val_loader,
        device="cuda",
        use_amp=True,
        checkpoint_dir="checkpoints",
        scheduler_g=None,
        scheduler_d=None,
        checkpoint_interval=1,
    ):

        self.device = torch.device(device)

        self.generator = generator.to(self.device)
        self.discriminator = discriminator.to(self.device)

        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d

        self.scheduler_g = scheduler_g
        self.scheduler_d = scheduler_d

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.use_amp = use_amp and self.device.type == "cuda"

        self.scaler = GradScaler(
            enabled=self.use_amp,
        )

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir
        )

        self.checkpoint_interval = checkpoint_interval

        self.start_epoch = 1
        self.global_step = 0
        self.best_val_loss = float("inf")

        print("=" * 60)
        print("TRAINER INITIALIZED")
        print("=" * 60)
        print(f"Device       : {self.device}")
        print(f"AMP          : {self.use_amp}")
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches  : {len(val_loader)}")
        print("=" * 60)

    def autocast_context(self):
        return autocast(
            enabled=self.use_amp,
            dtype=torch.float16,
        )

    def train_one_epoch(self, train_step_fn, epoch):

        self.generator.train()
        self.discriminator.train()

        total_metrics = {}
        num_batches = 0

        for batch_idx, batch in enumerate(self.train_loader):

            # Callback melakukan:
            # 1. Forward D dan G
            # 2. Backward menggunakan self.scaler
            # 3. Optimizer step untuk D dan G
            # 4. scaler.update()
            #
            # Callback harus menggunakan:
            # with trainer.autocast_context():

            metrics = train_step_fn(
                batch=batch,
                trainer=self,
            )

            if not isinstance(metrics, dict):
                raise TypeError(
                    "train_step_fn must return a metrics dictionary."
                )

            for key, value in metrics.items():

                if torch.is_tensor(value):
                    value = value.detach().float().item()

                total_metrics[key] = (
                    total_metrics.get(key, 0.0) + float(value)
                )

            num_batches += 1
            self.global_step += 1

            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch {epoch} | "
                    f"Batch {batch_idx + 1}/{len(self.train_loader)} | "
                    f"Step {self.global_step}"
                )

        averaged = {
            key: value / max(num_batches, 1)
            for key, value in total_metrics.items()
        }

        return averaged

    @torch.no_grad()
    def validate(self, validation_step_fn, epoch):

        self.generator.eval()
        self.discriminator.eval()

        total_metrics = {}
        num_batches = 0

        for batch in self.val_loader:

            metrics = validation_step_fn(
                batch=batch,
                trainer=self,
            )

            if not isinstance(metrics, dict):
                raise TypeError(
                    "validation_step_fn must return a metrics dictionary."
                )

            for key, value in metrics.items():

                if torch.is_tensor(value):
                    value = value.detach().float().item()

                total_metrics[key] = (
                    total_metrics.get(key, 0.0) + float(value)
                )

            num_batches += 1

        averaged = {
            key: value / max(num_batches, 1)
            for key, value in total_metrics.items()
        }

        print(f"\nValidation - Epoch {epoch}")

        for key, value in averaged.items():
            print(f"{key:20s}: {value:.6f}")

        return averaged

    def save_checkpoint(self, epoch, filename="latest.pt"):

        return self.checkpoint_manager.save(
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            scheduler_g=self.scheduler_g,
            scheduler_d=self.scheduler_d,
            scaler=self.scaler,
            epoch=epoch,
            global_step=self.global_step,
            best_val_loss=self.best_val_loss,
            filename=filename,
        )

    def resume(self, checkpoint_path):

        state = self.checkpoint_manager.load(
            path=checkpoint_path,
            generator=self.generator,
            discriminator=self.discriminator,
            optimizer_g=self.optimizer_g,
            optimizer_d=self.optimizer_d,
            scheduler_g=self.scheduler_g,
            scheduler_d=self.scheduler_d,
            scaler=self.scaler,
            device=self.device,
        )

        self.start_epoch = state["start_epoch"]
        self.global_step = state["global_step"]
        self.best_val_loss = state["best_val_loss"]

        print("[RESUME] Training state restored.")

    def fit(
        self,
        train_step_fn,
        validation_step_fn,
        epochs,
    ):

        print("\nSTARTING TRAINING")
        print(f"Epochs: {epochs}")
        print(f"Starting epoch: {self.start_epoch}")

        for epoch in range(self.start_epoch, epochs + 1):

            print("\n" + "=" * 60)
            print(f"EPOCH {epoch}/{epochs}")
            print("=" * 60)

            train_metrics = self.train_one_epoch(
                train_step_fn,
                epoch,
            )

            print("\nTraining metrics:")

            for key, value in train_metrics.items():
                print(f"{key:20s}: {value:.6f}")

            val_metrics = self.validate(
                validation_step_fn,
                epoch,
            )

            # Gunakan validation loss sebagai metrik utama.
            if "val_loss" not in val_metrics:
                raise KeyError(
                    "validation_step_fn must return 'val_loss'."
                )

            current_val_loss = val_metrics["val_loss"]

            if current_val_loss < self.best_val_loss:

                self.best_val_loss = current_val_loss

                self.save_checkpoint(
                    epoch,
                    filename="best.pt",
                )

                print("[BEST] New best checkpoint saved.")

            if self.scheduler_g is not None:
                self.scheduler_g.step()

            if self.scheduler_d is not None:
                self.scheduler_d.step()

            if epoch % self.checkpoint_interval == 0:

                self.save_checkpoint(
                    epoch,
                    filename="latest.pt",
                )

        print("\nTRAINING FINISHED")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
