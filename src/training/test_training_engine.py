
import os
import shutil
import torch
import torch.nn as nn

from src.training.model_trainer import Trainer


# ============================================================
# DUMMY MODELS
# Hanya untuk menguji infrastruktur training engine.
# Tidak menggunakan atau mengubah model voice conversion.
# ============================================================

class DummyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 4)

    def forward(self, x):
        return self.net(x)


class DummyDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Linear(4, 1)

    def forward(self, x):
        return self.net(x)


# ============================================================
# DUMMY DATA
# ============================================================

def create_dummy_loader(num_batches=4, batch_size=4):

    loader = []

    for _ in range(num_batches):

        x = torch.randn(batch_size, 4)
        y = torch.randn(batch_size, 4)

        loader.append({
            "x": x,
            "y": y,
        })

    return loader


# ============================================================
# TRAIN STEP
# Menguji AMP, backward, dan kedua optimizer.
# ============================================================

def train_step_fn(batch, trainer):

    x = batch["x"].to(trainer.device)
    y = batch["y"].to(trainer.device)

    trainer.optimizer_g.zero_grad(set_to_none=True)
    trainer.optimizer_d.zero_grad(set_to_none=True)

    # -------------------------
    # 1. Update Discriminator
    # -------------------------

    with trainer.autocast_context():

        with torch.no_grad():
            fake = trainer.generator(x)

        real_score = trainer.discriminator(y)
        fake_score = trainer.discriminator(fake.detach())

        loss_d = (
            (real_score - 1.0).pow(2).mean()
            + fake_score.pow(2).mean()
        )

    trainer.scaler.scale(loss_d).backward()
    trainer.scaler.step(trainer.optimizer_d)

    # -------------------------
    # 2. Update Generator
    # -------------------------

    with trainer.autocast_context():

        fake = trainer.generator(x)
        fake_score = trainer.discriminator(fake)

        loss_g = (
            (fake - y).abs().mean()
            + (fake_score - 1.0).pow(2).mean()
        )

    trainer.scaler.scale(loss_g).backward()
    trainer.scaler.step(trainer.optimizer_g)

    # Update scaler setelah kedua optimizer.
    trainer.scaler.update()

    return {
        "loss_g": loss_g,
        "loss_d": loss_d,
    }


# ============================================================
# VALIDATION STEP
# Tidak melakukan backward atau optimizer step.
# ============================================================

def validation_step_fn(batch, trainer):

    x = batch["x"].to(trainer.device)
    y = batch["y"].to(trainer.device)

    with trainer.autocast_context():

        fake = trainer.generator(x)

        val_loss = (fake - y).abs().mean()

    return {
        "val_loss": val_loss,
    }


# ============================================================
# MAIN TEST
# ============================================================

def main():

    print("=" * 65)
    print("FINAL TRAINING ENGINE INTEGRATION TEST")
    print("=" * 65)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")

    checkpoint_dir = "checkpoints/test_engine"

    # Bersihkan hasil test sebelumnya agar hasil tidak tertukar.
    if os.path.exists(checkpoint_dir):
        shutil.rmtree(checkpoint_dir)

    os.makedirs(checkpoint_dir, exist_ok=True)

    train_loader = create_dummy_loader()
    val_loader = create_dummy_loader(num_batches=2)

    # -------------------------
    # 1. Initialize models
    # -------------------------

    print("\n[1/6] Initializing models and optimizers...")

    generator = DummyGenerator()
    discriminator = DummyDiscriminator()

    optimizer_g = torch.optim.AdamW(
        generator.parameters(),
        lr=1e-3,
    )

    optimizer_d = torch.optim.AdamW(
        discriminator.parameters(),
        lr=1e-3,
    )

    trainer = Trainer(
        generator=generator,
        discriminator=discriminator,
        optimizer_g=optimizer_g,
        optimizer_d=optimizer_d,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        use_amp=True,
        checkpoint_dir=checkpoint_dir,
        checkpoint_interval=1,
    )

    print("[PASS] Trainer initialized.")

    # -------------------------
    # 2. AMP and training step
    # -------------------------

    print("\n[2/6] Testing AMP and training step...")

    before_g = {
        key: value.detach().clone()
        for key, value in trainer.generator.state_dict().items()
    }

    before_d = {
        key: value.detach().clone()
        for key, value in trainer.discriminator.state_dict().items()
    }

    metrics = trainer.train_one_epoch(
        train_step_fn,
        epoch=1,
    )

    changed_g = any(
        not torch.equal(before_g[key], value)
        for key, value in trainer.generator.state_dict().items()
    )

    changed_d = any(
        not torch.equal(before_d[key], value)
        for key, value in trainer.discriminator.state_dict().items()
    )

    assert changed_g, "Generator parameters did not change."
    assert changed_d, "Discriminator parameters did not change."

    assert torch.isfinite(torch.tensor(metrics["loss_g"]))
    assert torch.isfinite(torch.tensor(metrics["loss_d"]))

    print(f"Generator loss: {metrics['loss_g']:.6f}")
    print(f"Discriminator loss: {metrics['loss_d']:.6f}")
    print(f"AMP enabled: {trainer.use_amp}")
    print("[PASS] Forward, backward, AMP, and optimizer updates.")

    # -------------------------
    # 3. Validation
    # -------------------------

    print("\n[3/6] Testing validation...")

    before_validation = {
        key: value.detach().clone()
        for key, value in trainer.generator.state_dict().items()
    }

    val_metrics = trainer.validate(
        validation_step_fn,
        epoch=1,
    )

    after_validation = trainer.generator.state_dict()

    unchanged = all(
        torch.equal(before_validation[key], after_validation[key])
        for key in before_validation
    )

    assert unchanged, "Validation changed Generator parameters."
    assert torch.isfinite(torch.tensor(val_metrics["val_loss"]))

    print("[PASS] Validation completed without changing weights.")

    # -------------------------
    # 4. Checkpoint save
    # -------------------------

    print("\n[4/6] Testing checkpoint save...")

    trainer.best_val_loss = val_metrics["val_loss"]
    trainer.global_step = 4

    trainer.save_checkpoint(
        epoch=1,
        filename="latest.pt",
    )

    checkpoint_path = os.path.join(
        checkpoint_dir,
        "latest.pt",
    )

    assert os.path.isfile(checkpoint_path)

    print("[PASS] Checkpoint file created.")

    # -------------------------
    # 5. Checkpoint and resume
    # -------------------------

    print("\n[5/6] Testing checkpoint load and resume...")

    new_generator = DummyGenerator()
    new_discriminator = DummyDiscriminator()

    new_optimizer_g = torch.optim.AdamW(
        new_generator.parameters(),
        lr=1e-3,
    )

    new_optimizer_d = torch.optim.AdamW(
        new_discriminator.parameters(),
        lr=1e-3,
    )

    resumed_trainer = Trainer(
        generator=new_generator,
        discriminator=new_discriminator,
        optimizer_g=new_optimizer_g,
        optimizer_d=new_optimizer_d,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        use_amp=True,
        checkpoint_dir=checkpoint_dir,
    )

    resumed_trainer.resume(checkpoint_path)

    assert resumed_trainer.start_epoch == 2
    assert resumed_trainer.global_step == 4

    # Pastikan bobot model sama setelah resume.
    for key, value in trainer.generator.state_dict().items():
        assert torch.equal(
            value,
            resumed_trainer.generator.state_dict()[key],
        )

    for key, value in trainer.discriminator.state_dict().items():
        assert torch.equal(
            value,
            resumed_trainer.discriminator.state_dict()[key],
        )

    print("[PASS] Model weights restored.")
    print("[PASS] Resume epoch and global step restored.")

    # -------------------------
    # 6. Fit integration
    # -------------------------

    print("\n[6/6] Testing complete fit() integration...")

    fit_generator = DummyGenerator()
    fit_discriminator = DummyDiscriminator()

    fit_trainer = Trainer(
        generator=fit_generator,
        discriminator=fit_discriminator,
        optimizer_g=torch.optim.AdamW(
            fit_generator.parameters(),
            lr=1e-3,
        ),
        optimizer_d=torch.optim.AdamW(
            fit_discriminator.parameters(),
            lr=1e-3,
        ),
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        use_amp=True,
        checkpoint_dir=checkpoint_dir,
    )

    fit_trainer.fit(
        train_step_fn=train_step_fn,
        validation_step_fn=validation_step_fn,
        epochs=1,
    )

    assert os.path.isfile(
        os.path.join(checkpoint_dir, "best.pt")
    )

    assert os.path.isfile(
        os.path.join(checkpoint_dir, "latest.pt")
    )

    print("[PASS] Full fit() integration.")

    # -------------------------
    # FINAL RESULT
    # -------------------------

    print("\n" + "=" * 65)
    print("FINAL RESULT: ALL TRAINING ENGINE TESTS PASSED")
    print("=" * 65)

    print("AMP                 : PASSED")
    print("Generator update    : PASSED")
    print("Discriminator update: PASSED")
    print("Validation          : PASSED")
    print("Checkpoint save     : PASSED")
    print("Checkpoint load     : PASSED")
    print("Resume              : PASSED")
    print("Fit integration     : PASSED")

    print("\nREADY FOR REAL TRAINING PIPELINE.")


if __name__ == "__main__":
    main()
