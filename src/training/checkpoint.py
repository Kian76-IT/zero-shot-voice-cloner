
import os
import torch


class CheckpointManager:
    """
    Menyimpan dan memuat state training:
    - Generator
    - Discriminator
    - Optimizers
    - Schedulers
    - AMP GradScaler
    - Epoch dan global step
    - Best validation loss
    """

    def __init__(self, checkpoint_dir="checkpoints"):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)

    def save(
        self,
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        scheduler_g,
        scheduler_d,
        scaler,
        epoch,
        global_step,
        best_val_loss,
        filename="latest.pt",
    ):
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_val_loss": best_val_loss,

            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),

            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),

            "scheduler_g": (
                scheduler_g.state_dict()
                if scheduler_g is not None else None
            ),

            "scheduler_d": (
                scheduler_d.state_dict()
                if scheduler_d is not None else None
            ),

            "scaler": (
                scaler.state_dict()
                if scaler is not None else None
            ),

            "torch_rng_state": torch.get_rng_state(),

            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None
            ),
        }

        path = os.path.join(self.checkpoint_dir, filename)

        torch.save(state, path)

        print(f"[CHECKPOINT] Saved: {path}")

        return path

    def load(
        self,
        path,
        generator,
        discriminator,
        optimizer_g,
        optimizer_d,
        scheduler_g=None,
        scheduler_d=None,
        scaler=None,
        device="cuda",
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )

        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])

        optimizer_g.load_state_dict(checkpoint["optimizer_g"])
        optimizer_d.load_state_dict(checkpoint["optimizer_d"])

        if scheduler_g is not None and checkpoint["scheduler_g"] is not None:
            scheduler_g.load_state_dict(checkpoint["scheduler_g"])

        if scheduler_d is not None and checkpoint["scheduler_d"] is not None:
            scheduler_d.load_state_dict(checkpoint["scheduler_d"])

        if scaler is not None and checkpoint["scaler"] is not None:
            scaler.load_state_dict(checkpoint["scaler"])

        if "torch_rng_state" in checkpoint:
            torch.set_rng_state(checkpoint["torch_rng_state"])

        if (
            torch.cuda.is_available()
            and checkpoint.get("cuda_rng_state") is not None
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(f"[CHECKPOINT] Loaded: {path}")
        print(f"Resume epoch : {checkpoint['epoch'] + 1}")
        print(f"Global step  : {checkpoint['global_step']}")

        return {
            "start_epoch": checkpoint["epoch"] + 1,
            "global_step": checkpoint["global_step"],
            "best_val_loss": checkpoint["best_val_loss"],
        }
