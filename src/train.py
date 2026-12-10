"""
Train and evaluate one colorization experiment described by a YAML config.

Pipeline
--------
1. Read the YAML config and apply command-line overrides.
2. Build the train, validation, and test data loaders.
3. Build the model, loss, optimizer, and (optionally) an EMA copy of the model.
4. Train for the configured number of epochs. After every epoch:
     - compute the validation loss, plus PSNR/SSIM/LPIPS on epochs 1, 5, 10, ... and the last one,
     - keep the checkpoint with the lowest validation loss (`<name>_best.pt`),
     - save a full training state (`<name>_last.pt`) so an interrupted run can be resumed.
5. Reload the best checkpoint and evaluate it on the full test set (PSNR, SSIM, LPIPS, and FID).
6. Write the results to `results/metrics_summary.csv` and `results/history/`.

Usage
-----
    python -m src.train --config configs/baseline.yaml
    python -m src.train --config configs/m3_palette.yaml --resume
    python -m src.train --config configs/m3_palette.yaml --eval-only --sampling-steps 250

To run every experiment of the proposal (main runs and Scenarios 1-6), use `python -m src.experiments`,
which calls this script once per run. On Google Colab, use notebooks/03_train_on_colab.ipynb.
"""

import argparse
import copy
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset

from src.dataset import ColorizationDataset
from src.experiments import scenario_run_name
from src.metrics import ColorizationEvaluator
from src.models import build_model
from src.utils import count_parameters, lab_normalized_to_rgb, lab_normalized_to_rgb_torch, seed_everything

CHECKPOINT_DIR = Path("checkpoints")
HISTORY_DIR = Path("results/history")
SUMMARY_CSV = Path("results/metrics_summary.csv")

# Number of training images used to measure train-set PSNR/SSIM/LPIPS (for over/underfitting curves).
TRAIN_METRIC_SUBSET = 256


# ---------------------------------------------------------------------------
# Command line and configuration
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a colorization experiment from a YAML config.")
    parser.add_argument("--config", type=Path, required=True, help="Path to the experiment YAML file.")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch count (e.g. for a pilot run).")
    parser.add_argument("--sampling-steps", type=int, help="Override the DDIM sampling steps of a diffusion model (Scenario 6).")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and evaluate the best checkpoint on the test set.")
    parser.add_argument("--resume", action="store_true", help="Continue training from checkpoints/<experiment>_last.pt if it exists.")
    args = parser.parse_args()

    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.sampling_steps is not None and args.sampling_steps < 1:
        parser.error("--sampling-steps must be positive")
    return args


def load_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Read the YAML config and apply the command-line overrides."""
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.sampling_steps is not None:
        cfg["model"]["sampling_steps"] = args.sampling_steps
        if args.eval_only:
            cfg["scenario"] = "sampling_steps"
    return cfg


def results_name(cfg: Dict[str, Any], args: argparse.Namespace) -> str:
    """
    Name used for the results files.

    An evaluation-only run with a different number of sampling steps (Scenario 6) gets a
    `__sampling_steps_<N>` suffix, so it adds a new row instead of overwriting the trained run's row.
    """
    name = cfg["experiment_name"]
    if args.eval_only and args.sampling_steps is not None:
        name = scenario_run_name(name, "sampling_steps", args.sampling_steps)
    return name


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class DataLoaders:
    train: DataLoader          # shuffled, with horizontal-flip augmentation
    val: DataLoader            # full validation split
    train_sample: DataLoader   # fixed subset of training images, no augmentation (for train metrics)
    test: DataLoader           # full test split


def build_dataloaders(cfg: Dict[str, Any], device: torch.device) -> DataLoaders:
    data_cfg = cfg["data"]
    seed = int(cfg.get("seed", 42))
    splits_dir = Path(data_cfg["splits_dir"])
    image_dir = Path(data_cfg["processed_dir"])
    image_size = int(data_cfg.get("image_size", 256))
    batch_size = int(cfg["training"]["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 4))
    if os.name == "nt":
        num_workers = min(num_workers, 2)  # Windows worker processes are slow to start
    pin_memory = device.type == "cuda"

    def dataset(split: str, augment: bool = False) -> ColorizationDataset:
        return ColorizationDataset(splits_dir / f"{split}.csv", image_dir, image_size, augment=augment)

    train_loader = DataLoader(
        dataset("train", augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        drop_last=True,
    )

    train_eval_ds = dataset("train")
    subset_rng = np.random.default_rng(seed)
    subset_indices = subset_rng.choice(
        len(train_eval_ds), min(TRAIN_METRIC_SUBSET, len(train_eval_ds)), replace=False
    )
    eval_loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    train_sample_loader = DataLoader(
        Subset(train_eval_ds, subset_indices.tolist()),
        generator=torch.Generator().manual_seed(seed),
        **eval_loader_kwargs,
    )

    return DataLoaders(
        train=train_loader,
        val=DataLoader(dataset("val"), shuffle=False, **eval_loader_kwargs),
        train_sample=train_sample_loader,
        test=DataLoader(dataset("test"), shuffle=False, **eval_loader_kwargs),
    )


# ---------------------------------------------------------------------------
# Model, loss, optimizer, EMA
# ---------------------------------------------------------------------------

def build_optimizer(model: nn.Module, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    name = train_cfg["optimizer"].lower()
    lr = float(train_cfg["lr"])
    weight_decay = float(train_cfg.get("weight_decay", 0.0))
    # beta1 = 0.9 is the Adam default; GANs commonly use 0.5 (set `adam_beta1` in the config).
    betas = (float(train_cfg.get("adam_beta1", 0.9)), 0.999)
    params = [p for p in model.parameters() if p.requires_grad]
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=betas, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_criterion(loss_name: str) -> nn.Module:
    """
    Loss on the predicted ab channels. It is the training loss of the regression models and the
    validation loss of the GAN; diffusion models compute their own loss.
    """
    name = loss_name.lower()
    if name in ("mse", "l2"):
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unsupported loss: {loss_name}")


def is_diffusion(model: nn.Module) -> bool:
    return bool(getattr(model, "is_diffusion", False))


def is_gan(model: nn.Module) -> bool:
    return bool(getattr(model, "is_gan", False))


def inference_module(model: nn.Module) -> nn.Module:
    """The part of the model used to colorize images (a GAN's discriminator is only needed for training)."""
    return model.generator if is_gan(model) else model


def create_ema_model(model: nn.Module) -> nn.Module:
    """A frozen copy of the model whose weights track an exponential moving average of the trained weights."""
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float, step: int) -> None:
    """
    ema = decay * ema + (1 - decay) * weights.

    The decay ramps up from 0.1 during the first steps, so the EMA model is useful early in training
    instead of staying close to the random initial weights.
    """
    decay = min(decay, (1.0 + step) / (10.0 + step))
    ema_params = list(ema_model.parameters())
    model_params = [p.detach() for p in model.parameters()]
    if ema_params:
        torch._foreach_lerp_(ema_params, model_params, 1.0 - decay)
    ema_buffers = list(ema_model.buffers())
    model_buffers = list(model.buffers())
    if ema_buffers:
        torch._foreach_copy_(ema_buffers, model_buffers)


@dataclass
class Experiment:
    """Everything one run needs, built once in `build_experiment`."""

    cfg: Dict[str, Any]
    name: str                          # results name (may carry a __sampling_steps_<N> suffix)
    checkpoint_name: str               # checkpoints always use the config's experiment_name
    device: torch.device
    loaders: DataLoaders
    model: nn.Module
    ema_model: Optional[nn.Module]
    criterion: nn.Module
    optimizer: torch.optim.Optimizer   # for a GAN: the generator's optimizer
    scaler: torch.amp.GradScaler
    evaluator: ColorizationEvaluator
    use_amp: bool
    seed: int
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None
    disc_optimizer: Optional[torch.optim.Optimizer] = None  # GAN only
    disc_scaler: Optional[torch.amp.GradScaler] = None      # GAN only
    disc_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None  # GAN only

    @property
    def eval_model(self) -> nn.Module:
        """The weights used for validation, checkpoints, and testing."""
        return self.ema_model if self.ema_model is not None else self.model

    @property
    def best_checkpoint(self) -> Path:
        return CHECKPOINT_DIR / f"{self.checkpoint_name}_best.pt"

    @property
    def last_checkpoint(self) -> Path:
        return CHECKPOINT_DIR / f"{self.checkpoint_name}_last.pt"

    @property
    def freeze_epochs(self) -> int:
        return int(self.cfg["model"].get("freeze_encoder_epochs", 0))


def build_scheduler(
    optimizer: torch.optim.Optimizer, train_cfg: Dict[str, Any]
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    name = str(train_cfg.get("lr_scheduler", "none")).lower()
    if name in ("none", ""):
        return None
    if name == "cosine":
        epochs = max(1, int(train_cfg["epochs"]))
        min_lr = float(train_cfg.get("min_lr", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)
    raise ValueError(f"Unsupported lr_scheduler: {name}")


def build_experiment(cfg: Dict[str, Any], name: str, device: torch.device) -> Experiment:
    # Keep this order: model and LPIPS initialization consume the global random state.
    loaders = build_dataloaders(cfg, device)

    model = build_model(cfg["model"]).to(device)
    train_cfg = cfg["training"]
    init_ckpt = train_cfg.get("init_checkpoint")
    if init_ckpt:
        ckpt_path = Path(init_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"init_checkpoint not found: {ckpt_path}")
        saved = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        print(f"[INIT] Loaded weights from {ckpt_path} (epoch {saved.get('epoch', '?')})")

    total, trainable = count_parameters(model)
    print(f"[MODEL] Total params: {total:,} | Trainable: {trainable:,}")
    if is_diffusion(model):
        print(f"[MODEL] Diffusion: DDIM sampling with {model.sampling_steps} steps")
    if is_gan(model):
        print(
            f"[MODEL] GAN: generator {count_parameters(model.generator)[0]:,} params, "
            f"discriminator {count_parameters(model.discriminator)[0]:,} params"
        )

    criterion = build_criterion(train_cfg["loss"])
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    if is_gan(model):
        # Generator and discriminator are trained by separate optimizers with the same settings.
        optimizer = build_optimizer(model.generator, train_cfg)
        disc_optimizer = build_optimizer(model.discriminator, train_cfg)
        disc_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        disc_scheduler = build_scheduler(disc_optimizer, train_cfg)
    else:
        optimizer = build_optimizer(model, train_cfg)
        disc_optimizer, disc_scaler, disc_scheduler = None, None, None
    scheduler = build_scheduler(optimizer, train_cfg)
    evaluator = ColorizationEvaluator(device)
    ema_model = create_ema_model(model) if float(train_cfg.get("ema_decay", 0.0)) > 0 else None

    return Experiment(
        disc_optimizer=disc_optimizer,
        disc_scaler=disc_scaler,
        disc_scheduler=disc_scheduler,
        scheduler=scheduler,
        cfg=cfg,
        name=name,
        checkpoint_name=cfg["experiment_name"],
        device=device,
        loaders=loaders,
        model=model,
        ema_model=ema_model,
        criterion=criterion,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=use_amp),
        evaluator=evaluator,
        use_amp=use_amp,
        seed=int(cfg.get("seed", 42)),
    )


def set_encoder_frozen(exp: Experiment, frozen: bool) -> None:
    """Freeze or unfreeze a pretrained encoder and rebuild the optimizer for the new trainable set."""
    exp.model.set_encoder_trainable(not frozen)
    exp.optimizer = build_optimizer(exp.model, exp.cfg["training"])


# ---------------------------------------------------------------------------
# One pass over the data
# ---------------------------------------------------------------------------

def optimizer_step(loss: torch.Tensor, optimizer: torch.optim.Optimizer, scaler: torch.amp.GradScaler) -> None:
    """Backpropagate and update with mixed-precision loss scaling."""
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def perceptual_lpips_loss(exp: Experiment, L: torch.Tensor, pred_ab: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    pred_rgb = lab_normalized_to_rgb_torch(L, pred_ab)
    gt_rgb = lab_normalized_to_rgb_torch(L, ab)
    return exp.evaluator.lpips_fn(pred_rgb * 2.0 - 1.0, gt_rgb * 2.0 - 1.0).mean()


def regression_step(
    exp: Experiment, L: torch.Tensor, ab: torch.Tensor, accum_steps: int = 1
) -> Dict[str, torch.Tensor]:
    """Baseline and U-Net: predict ab and minimize pixel loss plus optional LPIPS perceptual loss."""
    lpips_weight = float(exp.cfg["training"].get("lpips_weight", 0.0))
    with torch.amp.autocast(device_type=exp.device.type, enabled=exp.use_amp):
        pred_ab = exp.model(L)
        pixel_loss = exp.criterion(pred_ab, ab)
        loss = pixel_loss
        if lpips_weight > 0.0:
            loss = loss + lpips_weight * perceptual_lpips_loss(exp, L, pred_ab, ab)
    exp.scaler.scale(loss / accum_steps).backward()
    return {"loss": pixel_loss.detach()}


def diffusion_step(
    exp: Experiment, L: torch.Tensor, ab: torch.Tensor, accum_steps: int = 1
) -> Dict[str, torch.Tensor]:
    """Palette: predict the noise added at a random timestep (see PaletteColorizer.diffusion_loss)."""
    with torch.amp.autocast(device_type=exp.device.type, enabled=exp.use_amp):
        loss = exp.model.diffusion_loss(L, ab)
    exp.scaler.scale(loss / accum_steps).backward()
    return {"loss": loss.detach()}


def gan_step(
    exp: Experiment, L: torch.Tensor, ab: torch.Tensor, accum_steps: int = 1
) -> Dict[str, torch.Tensor]:
    """
    Pix2Pix: first update the discriminator, then the generator.

    The reported "loss" is the generator's L1 part, so it can be compared with the validation L1 loss.
    """
    model = exp.model
    l1_weight = float(exp.cfg["training"].get("l1_weight", 100.0))

    # 1. Discriminator: real pairs -> 1, generated pairs -> 0. The fake is detached so G is not updated.
    with torch.amp.autocast(device_type=exp.device.type, enabled=exp.use_amp):
        ab_fake = model.generator(L)
        d_loss = model.discriminator_loss(L, ab, ab_fake.detach())
    optimizer_step(d_loss, exp.disc_optimizer, exp.disc_scaler)

    # 2. Generator: fool the (frozen) discriminator and stay close to the true colors.
    lpips_weight = float(exp.cfg["training"].get("lpips_weight", 0.0))
    model.discriminator.requires_grad_(False)
    with torch.amp.autocast(device_type=exp.device.type, enabled=exp.use_amp):
        g_loss, parts = model.generator_loss(L, ab, ab_fake, l1_weight)
        if lpips_weight > 0.0:
            g_loss = g_loss + lpips_weight * perceptual_lpips_loss(exp, L, ab_fake, ab)
    optimizer_step(g_loss, exp.optimizer, exp.scaler)
    model.discriminator.requires_grad_(True)

    return {"loss": parts["l1"].detach(), "g_adv_loss": parts["adv"].detach(), "d_loss": d_loss.detach()}


def train_one_epoch(exp: Experiment, global_step: int) -> Tuple[Dict[str, float], int]:
    """
    Run one epoch of training.

    Returns ({"loss": mean training loss, plus GAN-only extras}, updated global step).
    """
    gan = is_gan(exp.model)
    if gan:
        step = gan_step
    elif is_diffusion(exp.model):
        step = diffusion_step
    else:
        step = regression_step
    accum_steps = 1 if gan else max(1, int(exp.cfg["training"].get("grad_accum_steps", 1)))
    ema_decay = float(exp.cfg["training"].get("ema_decay", 0.0))
    exp.model.train()
    if not gan:
        exp.optimizer.zero_grad(set_to_none=True)

    sums: Dict[str, torch.Tensor] = {}
    n_images = 0
    num_batches = len(exp.loaders.train)

    for batch_idx, (L, ab, _) in enumerate(exp.loaders.train, start=1):
        L = L.to(exp.device, non_blocking=True)
        ab = ab.to(exp.device, non_blocking=True)

        losses = step(exp, L, ab, accum_steps)
        should_step = gan or (batch_idx % accum_steps == 0) or (batch_idx == num_batches)
        if should_step:
            if not gan:
                exp.scaler.step(exp.optimizer)
                exp.scaler.update()
                exp.optimizer.zero_grad(set_to_none=True)
            if exp.ema_model is not None:
                update_ema(exp.ema_model, exp.model, ema_decay, global_step)
            global_step += 1

        batch_n = L.size(0)
        for key, value in losses.items():
            sums[key] = sums[key] + value * batch_n if key in sums else value * batch_n
        n_images += batch_n

    return {key: float((total / max(n_images, 1)).item()) for key, total in sums.items()}, global_step


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    evaluator: Optional[ColorizationEvaluator] = None,
    use_amp: bool = True,
    seed: int = 42,
    max_metric_samples: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute the mean loss over `loader`, and PSNR/SSIM/LPIPS (plus FID if the evaluator has it
    enabled) when an `evaluator` is given.

    For diffusion models the loss is the denoising loss, and colors are generated with DDIM sampling.
    A fixed `seed` makes both repeatable, so results from different epochs are comparable.
    `max_metric_samples` limits how many images are colorized for the metrics (sampling is slow).
    """
    model.eval()
    if evaluator is not None:
        evaluator.reset()

    diffusion = is_diffusion(model)
    generator = torch.Generator(device=device).manual_seed(seed) if diffusion else None
    loss_sum, n_images, n_metric_images = 0.0, 0, 0

    for L, ab, _ in loader:
        L = L.to(device, non_blocking=True)
        ab = ab.to(device, non_blocking=True)
        want_metrics = evaluator is not None and (
            max_metric_samples is None or n_metric_images < max_metric_samples
        )

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            if diffusion:
                loss = model.diffusion_loss(L, ab, generator=generator)
                pred_ab = model(L, generator=generator) if want_metrics else None
            else:
                pred_ab = model(L)
                loss = criterion(pred_ab, ab)

        loss_sum += float(loss.item()) * L.size(0)
        n_images += L.size(0)

        if want_metrics:
            n_metric_images += L.size(0)
            evaluator.update(lab_normalized_to_rgb(L, pred_ab), lab_normalized_to_rgb(L, ab))

    results = {"loss": loss_sum / max(n_images, 1)}
    if evaluator is not None:
        results.update(evaluator.compute())
    return results


def evaluate(
    exp: Experiment,
    loader: DataLoader,
    with_metrics: bool,
    metric_limit: Optional[int],
    evaluator: Optional[ColorizationEvaluator] = None,
) -> Dict[str, float]:
    """Evaluate the EMA/eval model on `loader`; `evaluator` defaults to the experiment's (no FID)."""
    return evaluate_loader(
        exp.eval_model,
        loader,
        exp.criterion,
        exp.device,
        evaluator=(evaluator or exp.evaluator) if with_metrics else None,
        use_amp=exp.use_amp,
        seed=exp.seed,
        max_metric_samples=metric_limit,
    )


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

@dataclass
class TrainingState:
    """Progress that must survive an interruption."""

    epoch: int = 0
    global_step: int = 0
    best_val_loss: float = float("inf")
    best_epoch: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)
    train_time_sec: float = 0.0


def save_best_checkpoint(exp: Experiment, epoch: int, val_loss: float) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": exp.eval_model.state_dict(),
            "config": exp.cfg,
            "val_loss": val_loss,
        },
        exp.best_checkpoint,
    )


def save_last_checkpoint(exp: Experiment, state: TrainingState) -> None:
    """Save everything needed to continue training exactly where it stopped, including random states."""
    payload = {
        "epoch": state.epoch,
        "model_state_dict": exp.model.state_dict(),
        "ema_state_dict": exp.ema_model.state_dict() if exp.ema_model is not None else None,
        "optimizer_state_dict": exp.optimizer.state_dict(),
        "scaler_state_dict": exp.scaler.state_dict(),
        "scheduler_state_dict": exp.scheduler.state_dict() if exp.scheduler is not None else None,
        "disc_optimizer_state_dict": exp.disc_optimizer.state_dict() if exp.disc_optimizer is not None else None,
        "disc_scaler_state_dict": exp.disc_scaler.state_dict() if exp.disc_scaler is not None else None,
        "disc_scheduler_state_dict": exp.disc_scheduler.state_dict() if exp.disc_scheduler is not None else None,
        "global_step": state.global_step,
        "best_val_loss": state.best_val_loss,
        "best_epoch": state.best_epoch,
        "history": state.history,
        "train_time_sec": state.train_time_sec,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if exp.device.type == "cuda" else None,
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "config": exp.cfg,
    }
    tmp_path = exp.last_checkpoint.with_suffix(".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(exp.last_checkpoint)  # atomic: a crash never leaves a half-written checkpoint


def load_last_checkpoint(exp: Experiment) -> TrainingState:
    saved = torch.load(exp.last_checkpoint, map_location=exp.device, weights_only=False)
    exp.model.load_state_dict(saved["model_state_dict"])
    if exp.ema_model is not None:
        exp.ema_model.load_state_dict(saved["ema_state_dict"])

    next_epoch = int(saved["epoch"]) + 1
    if exp.freeze_epochs > 0 and hasattr(exp.model, "set_encoder_trainable"):
        set_encoder_frozen(exp, frozen=next_epoch <= exp.freeze_epochs)
    exp.optimizer.load_state_dict(saved["optimizer_state_dict"])
    exp.scaler.load_state_dict(saved["scaler_state_dict"])
    if exp.scheduler is not None and saved.get("scheduler_state_dict") is not None:
        exp.scheduler.load_state_dict(saved["scheduler_state_dict"])
    if exp.disc_optimizer is not None:
        exp.disc_optimizer.load_state_dict(saved["disc_optimizer_state_dict"])
        exp.disc_scaler.load_state_dict(saved["disc_scaler_state_dict"])
        if exp.disc_scheduler is not None and saved.get("disc_scheduler_state_dict") is not None:
            exp.disc_scheduler.load_state_dict(saved["disc_scheduler_state_dict"])

    torch.set_rng_state(saved["torch_rng_state"].cpu())
    if exp.device.type == "cuda" and saved.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng_state"]])
    np.random.set_state(saved["numpy_rng_state"])
    random.setstate(saved["python_rng_state"])

    return TrainingState(
        epoch=int(saved["epoch"]),
        global_step=int(saved["global_step"]),
        best_val_loss=float(saved["best_val_loss"]),
        best_epoch=int(saved["best_epoch"]),
        history=list(saved["history"]),
        train_time_sec=float(saved["train_time_sec"]),
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def should_compute_metrics(epoch: int, total_epochs: int) -> bool:
    """PSNR/SSIM/LPIPS are slow, so they run on epoch 1, every 5th epoch, and the last epoch."""
    return epoch == 1 or epoch % 5 == 0 or epoch == total_epochs


def history_record(
    epoch: int, train_losses: Dict[str, float], val: Dict[str, float], train: Dict[str, float], seconds: float
) -> Dict[str, Any]:
    def metric(results: Dict[str, float], key: str) -> float:
        return round(results[key], 4) if key in results else np.nan

    record = {
        "epoch": epoch,
        "train_loss": round(train_losses["loss"], 6),
        "val_loss": round(val["loss"], 6),
        "val_psnr": metric(val, "psnr"),
        "val_ssim": metric(val, "ssim"),
        "val_lpips": metric(val, "lpips"),
        "train_psnr": metric(train, "psnr"),
        "train_ssim": metric(train, "ssim"),
        "train_lpips": metric(train, "lpips"),
        "epoch_time_sec": round(seconds, 2),
    }
    # GAN-only columns: the generator's adversarial loss and the discriminator loss.
    for key, value in train_losses.items():
        if key != "loss":
            record[f"train_{key}"] = round(value, 6)
    return record


def train(exp: Experiment, state: TrainingState) -> None:
    """Train from `state.epoch + 1` up to the configured number of epochs."""
    total_epochs = int(exp.cfg["training"]["epochs"])
    metric_limit = exp.cfg["data"].get("val_metric_samples")
    metric_limit = int(metric_limit) if metric_limit else None
    can_freeze = exp.freeze_epochs > 0 and hasattr(exp.model, "set_encoder_trainable")
    # "best": keep the epoch with the lowest validation loss. "last": always keep the latest epoch.
    keep_last = exp.cfg["training"].get("select_checkpoint", "best") == "last"

    time_before_session = state.train_time_sec
    session_start = time.perf_counter()

    for epoch in range(state.epoch + 1, total_epochs + 1):
        epoch_start = time.perf_counter()
        if can_freeze and epoch == 1:
            set_encoder_frozen(exp, frozen=True)
        elif can_freeze and epoch == exp.freeze_epochs + 1:
            set_encoder_frozen(exp, frozen=False)

        train_losses, state.global_step = train_one_epoch(exp, state.global_step)
        if exp.scheduler is not None:
            exp.scheduler.step()
        if exp.disc_scheduler is not None:
            exp.disc_scheduler.step()

        with_metrics = should_compute_metrics(epoch, total_epochs)
        val = evaluate(exp, exp.loaders.val, with_metrics, metric_limit)
        train_metrics = evaluate(exp, exp.loaders.train_sample, True, metric_limit) if with_metrics else {}
        epoch_seconds = time.perf_counter() - epoch_start

        if keep_last or val["loss"] < state.best_val_loss:
            state.best_val_loss = val["loss"]
            state.best_epoch = epoch
            save_best_checkpoint(exp, epoch, val["loss"])

        state.history.append(history_record(epoch, train_losses, val, train_metrics, epoch_seconds))
        pd.DataFrame(state.history).to_csv(HISTORY_DIR / f"{exp.name}_history.csv", index=False)

        metric_text = (
            f" | val_psnr={val['psnr']:.2f} dB, val_ssim={val['ssim']:.4f}, val_lpips={val['lpips']:.4f}"
            if with_metrics
            else ""
        )
        gan_text = (
            f" | g_adv={train_losses['g_adv_loss']:.4f}, d={train_losses['d_loss']:.4f}"
            if "d_loss" in train_losses
            else ""
        )
        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} ({epoch_seconds:5.1f}s) | "
            f"train_loss={train_losses['loss']:.5f} | val_loss={val['loss']:.5f}{gan_text}{metric_text}"
        )

        state.epoch = epoch
        state.train_time_sec = time_before_session + time.perf_counter() - session_start
        save_last_checkpoint(exp, state)

    state.train_time_sec = time_before_session + time.perf_counter() - session_start


# ---------------------------------------------------------------------------
# Test evaluation and results
# ---------------------------------------------------------------------------

def test(exp: Experiment) -> Tuple[Dict[str, float], float, int, float]:
    """Load the selected checkpoint (`<name>_best.pt`) and evaluate it on the full test set, including FID.

    FID compares the distribution of all colorized test images with the real ones, so it is computed
    only here (on all 1,200 test images) and not on the small validation subsets during training.
    The evaluator is created here so the Inception network is loaded only when it is needed.

    Returns (test results, test time in seconds, best epoch, best validation loss).
    """
    best = torch.load(exp.best_checkpoint, map_location=exp.device, weights_only=False)
    rule = exp.cfg["training"].get("select_checkpoint", "best")
    print(
        f"\n[EVAL] Loading {'last' if rule == 'last' else 'best'} checkpoint "
        f"(epoch {best['epoch']}, val_loss={best['val_loss']:.5f}) for test set..."
    )
    exp.eval_model.load_state_dict(best["model_state_dict"])

    test_evaluator = ColorizationEvaluator(exp.device, with_fid=True)
    start = time.perf_counter()
    results = evaluate(exp, exp.loaders.test, with_metrics=True, metric_limit=None, evaluator=test_evaluator)
    return results, time.perf_counter() - start, int(best["epoch"]), float(best["val_loss"])


def read_trained_run_summary(checkpoint_name: str) -> Dict[str, Any]:
    """Summary JSON written when the checkpoint was trained (used by --eval-only runs)."""
    path = HISTORY_DIR / f"{checkpoint_name}_summary.json"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_summary_row(
    exp: Experiment,
    test_results: Dict[str, float],
    test_seconds: float,
    best_epoch: int,
    best_val_loss: float,
    train_seconds: float,
    epochs: int,
    final_train_loss: float,
) -> Dict[str, Any]:
    train_cfg = exp.cfg["training"]
    # Size of the network used to colorize images (for Pix2Pix: the generator only).
    total_params, trainable_params = count_parameters(inference_module(exp.model))
    return {
        "experiment_name": exp.name,
        "model": exp.cfg["model"]["name"],
        "scenario": exp.cfg.get("scenario", "main"),
        "loss_fn": train_cfg["loss"],
        "optimizer": train_cfg["optimizer"],
        "lr": float(train_cfg["lr"]),
        "batch_size": int(train_cfg["batch_size"]) * int(train_cfg.get("grad_accum_steps", 1)),
        "epochs": epochs,
        "l1_weight": float(train_cfg.get("l1_weight", 100.0)) if is_gan(exp.model) else np.nan,
        "sampling_steps": int(exp.cfg["model"]["sampling_steps"]) if is_diffusion(exp.model) else np.nan,
        "best_epoch": best_epoch,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_time_sec": round(train_seconds, 1),
        "train_time_min": round(train_seconds / 60.0, 2),
        "test_time_sec": round(test_seconds, 1),
        "final_train_loss": final_train_loss,
        "best_val_loss": round(best_val_loss, 6),
        "test_loss": round(test_results["loss"], 6),
        "test_psnr": round(test_results["psnr"], 3),
        "test_ssim": round(test_results["ssim"], 4),
        "test_lpips": round(test_results["lpips"], 4),
        "test_fid": round(test_results["fid"], 3),
    }


def save_results(row: Dict[str, Any]) -> None:
    """Insert or replace this run's row in metrics_summary.csv and write its summary JSON."""
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([row])
    if SUMMARY_CSV.exists():
        previous = pd.read_csv(SUMMARY_CSV)
        previous = previous[previous["experiment_name"] != row["experiment_name"]]
        table = pd.concat([previous, table], ignore_index=True)
    table.to_csv(SUMMARY_CSV, index=False)

    with open(HISTORY_DIR / f"{row['experiment_name']}_summary.json", "w", encoding="utf-8") as f:
        json.dump(row, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def print_header(cfg: Dict[str, Any], name: str, device: torch.device) -> None:
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print("=" * 60)
    print(f"Experiment : {name}")
    print(f"Description: {cfg.get('description', '')}")
    print(f"Device     : {device} ({gpu})")
    print("=" * 60)


def main() -> None:
    args = parse_args()
    cfg = load_config(args)
    name = results_name(cfg, args)
    seed_everything(int(cfg.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print_header(cfg, name, device)

    exp = build_experiment(cfg, name, device)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    state = TrainingState()
    if args.eval_only:
        if not exp.best_checkpoint.exists():
            raise FileNotFoundError(f"--eval-only needs a trained checkpoint at {exp.best_checkpoint}")
    else:
        if args.resume and exp.last_checkpoint.exists():
            state = load_last_checkpoint(exp)
            print(f"[RESUME] Continuing from epoch {state.epoch + 1} (best epoch so far: {state.best_epoch})")
        elif args.resume:
            print(f"[RESUME] No checkpoint at {exp.last_checkpoint}; starting from epoch 1")
        train(exp, state)

    test_results, test_seconds, best_epoch, best_val_loss = test(exp)

    # Training facts come from this run, or from the original training run when only evaluating.
    epochs = int(cfg["training"]["epochs"])
    train_seconds = state.train_time_sec
    final_train_loss = round(state.history[-1]["train_loss"], 6) if state.history else np.nan
    if args.eval_only:
        trained = read_trained_run_summary(exp.checkpoint_name)
        epochs = int(trained.get("epochs", epochs))
        train_seconds = float(trained.get("train_time_sec", 0.0))
        final_train_loss = trained.get("final_train_loss", np.nan)

    print(
        f"[TEST] {name} -> "
        f"Loss: {test_results['loss']:.5f} | "
        f"PSNR: {test_results['psnr']:.2f} dB | "
        f"SSIM: {test_results['ssim']:.4f} | "
        f"LPIPS: {test_results['lpips']:.4f} | "
        f"FID: {test_results['fid']:.2f} | "
        f"Train time: {train_seconds / 60:.2f} min | "
        f"Test inference: {test_seconds:.1f} s"
    )

    save_results(build_summary_row(
        exp, test_results, test_seconds, best_epoch, best_val_loss,
        train_seconds, epochs, final_train_loss,
    ))


if __name__ == "__main__":
    main()
