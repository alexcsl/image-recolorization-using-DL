"""
Helpers for notebooks/03_train_on_colab.ipynb: train one model at a time and check its quality.

The notebook has one section per model. Each section calls:
    train_main(model)              train the main run (default settings)
    inspect_run(run_name)          test metrics, training curves, and sample colorizations of one run
    train_scenarios(model)         that model's scenarios: 1-4 (Baseline, U-Net), 5 (Pix2Pix), 6 (Palette)
    show_model_scenarios(model)    one table and one plot per scenario of that model

Everything delegates to src/experiments.py (planning, skipping finished runs, resuming) and
src/train.py (the actual training), so results are identical to running those from the command line.
"""

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from src import experiments as ex
from src.dataset import ColorizationDataset
from src.evaluate import colorize, load_trained_model
from src.models import build_model
from src.utils import count_parameters, lab_normalized_to_rgb

# model key -> name of its main run, e.g. "pix2pix" -> "m2_pix2pix"
MAIN_RUNS: Dict[str, str] = {key: ex.load_yaml(path)["experiment_name"] for key, path in ex.MODELS.items()}
# model key -> the scenarios that apply to it, in proposal order
MODEL_SCENARIOS: Dict[str, List[str]] = {
    key: [name for name, scenario in ex.SCENARIOS.items() if scenario.applies_to(key)] for key in ex.MODELS
}

SUMMARY_COLUMNS = [
    "experiment_name", "scenario", "epochs", "best_epoch", "train_time_min", "test_time_sec",
    "test_psnr", "test_ssim", "test_lpips", "test_fid",
]

# Settings applied to every run (set by the notebook, e.g. the number of data-loading workers).
SETTINGS: Dict[str, object] = {}
KEEP_LAST_CHECKPOINTS = False


def configure(num_workers: int, keep_last_checkpoints: bool = False) -> None:
    global KEEP_LAST_CHECKPOINTS
    SETTINGS["data.num_workers"] = num_workers
    KEEP_LAST_CHECKPOINTS = keep_last_checkpoints


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------

def planned_runs(models: List[str], scenarios: List[str]) -> List[ex.Run]:
    return ex.plan_runs({scenario: list(models) for scenario in scenarios}, dict(SETTINGS))


def show_plan(models: Optional[List[str]] = None) -> None:
    """Status of every run of the proposal, grouped by model."""
    for model in models or list(ex.MODELS):
        print(f"\n=== {ex.MODEL_LABELS[model]} ===")
        ex.print_plan(planned_runs([model], ["main"] + MODEL_SCENARIOS[model]))


def train_main(model: str) -> Dict[str, List[str]]:
    """Train (or resume, or skip if finished) the main run of one model."""
    return ex.execute(planned_runs([model], ["main"]), keep_last=KEEP_LAST_CHECKPOINTS)


def train_scenarios(model: str, scenarios: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """Train every scenario run of one model (or only the listed scenarios). Needs the main run first."""
    if ex.run_status(planned_runs([model], ["main"])[0]) != "done":
        print(f"Train and check the main run of {ex.MODEL_LABELS[model]} first.")
        return {"done": [], "skipped": [], "failed": []}
    return ex.execute(planned_runs([model], scenarios or MODEL_SCENARIOS[model]), keep_last=KEEP_LAST_CHECKPOINTS)


def reset_run(run_name: str) -> None:
    """Delete one run's checkpoints and results, so its training cell trains it again from epoch 1."""
    removed = []
    for path in [
        ex.CHECKPOINT_DIR / f"{run_name}_best.pt",
        ex.CHECKPOINT_DIR / f"{run_name}_last.pt",
        ex.HISTORY_DIR / f"{run_name}_history.csv",
        ex.HISTORY_DIR / f"{run_name}_summary.json",
    ]:
        if path.exists():
            path.unlink()
            removed.append(str(path))
    if ex.SUMMARY_CSV.exists():
        table = pd.read_csv(ex.SUMMARY_CSV)
        table[table["experiment_name"] != run_name].to_csv(ex.SUMMARY_CSV, index=False)
    print(f"Reset {run_name}: removed {removed or 'nothing'}")


# ---------------------------------------------------------------------------
# Sanity check and time estimate
# ---------------------------------------------------------------------------

def _one_training_step(model: torch.nn.Module, L: torch.Tensor, ab: torch.Tensor, lr: float) -> float:
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    with torch.amp.autocast("cuda", enabled=L.is_cuda):
        if getattr(model, "is_diffusion", False):
            loss = model.diffusion_loss(L, ab)
        elif getattr(model, "is_gan", False):
            fake = model.generator(L)
            loss = model.discriminator_loss(L, ab, fake.detach()) + model.generator_loss(L, ab, fake, 100.0)[0]
        else:
            loss = torch.nn.functional.l1_loss(model(L), ab)
    loss.backward()
    optimizer.step()
    return float(loss.item())


def measure_models(
    models: Optional[List[str]] = None, batch_size: Optional[int] = None
) -> Tuple[Dict[str, float], Optional[float]]:
    """
    One training step of every model on one real batch: checks that it fits in GPU memory and measures
    the step time. Returns ({model: seconds per training step}, seconds per Palette denoiser call).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ex.load_yaml(ex.MODELS["baseline"])
    dataset = ColorizationDataset(
        Path(cfg["data"]["splits_dir"]) / "train.csv", Path(cfg["data"]["processed_dir"]), 256, augment=True
    )
    keys = models or list(ex.MODELS)
    model_cfgs = {key: ex.load_yaml(ex.MODELS[key]) for key in keys}
    max_bs = max(batch_size or int(c["training"]["batch_size"]) for c in model_cfgs.values())
    L_all = torch.stack([dataset[i][0] for i in range(max_bs)]).to(device)
    ab_all = torch.stack([dataset[i][1] for i in range(max_bs)]).to(device)

    step_seconds, sample_seconds = {}, None
    for key in keys:
        model_cfg = model_cfgs[key]
        bs = batch_size or int(model_cfg["training"]["batch_size"])
        L, ab = L_all[:bs], ab_all[:bs]
        model = None
        try:
            model = build_model(model_cfg["model"]).to(device)
            lr = float(model_cfg["training"]["lr"])
            _one_training_step(model, L, ab, lr)  # warm-up (cuDNN picks its algorithms)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            loss = _one_training_step(model, L, ab, lr)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_seconds[key] = time.perf_counter() - start

            if getattr(model, "is_diffusion", False):  # one denoiser call = the unit of DDIM sampling cost
                with torch.no_grad(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                    start = time.perf_counter()
                    model.predict_noise(L, ab, torch.zeros(bs, dtype=torch.long, device=device))
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    sample_seconds = time.perf_counter() - start

            memory = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
            print(f"{ex.MODEL_LABELS[key]:22s} | bs={bs:<2d} | {count_parameters(model)[0]:>11,} params | "
                  f"loss {loss:.4f} | step {step_seconds[key]:.3f}s | peak GPU memory {memory:.1f} GB")
        finally:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return step_seconds, sample_seconds


def run_hours(run: ex.Run, step_seconds: Dict[str, float], sample_seconds: Optional[float]) -> float:
    """
    Rough GPU hours of one run: training steps (9,600 images per epoch, +15% for validation), plus for
    Palette the DDIM sampling of validation/train subsets on metric epochs and of the 1,200 test images.
    """
    bs = int(run.config["training"]["batch_size"])
    hours = 0.0
    if not run.eval_only:
        hours += run.epochs * (9600 / bs) * step_seconds[run.model] * 1.15 / 3600
    if run.model == "palette" and sample_seconds:
        steps = int(run.value) if run.eval_only else int(run.config["model"].get("sampling_steps", 50))
        metric_epochs = 0 if run.eval_only else len({1, run.epochs} | set(range(5, run.epochs + 1, 5)))
        val_samples = int(run.config["data"].get("val_metric_samples", 256))
        hours += math.ceil((metric_epochs * (val_samples * 2) + 1200) / bs) * steps * sample_seconds / 3600
    return hours


def estimate_hours(step_seconds: Dict[str, float], sample_seconds: Optional[float]) -> pd.DataFrame:
    """Remaining GPU hours per model, for its main run and for its scenarios (finished runs count 0)."""
    rows = []
    for model in step_seconds:
        def remaining(scenarios: List[str]) -> float:
            return sum(
                run_hours(run, step_seconds, sample_seconds)
                for run in planned_runs([model], scenarios)
                if ex.run_status(run) != "done"
            )

        main, scenarios = remaining(["main"]), remaining(MODEL_SCENARIOS[model])
        rows.append({"model": ex.MODEL_LABELS[model], "main run (h)": round(main, 1),
                     "scenarios (h)": round(scenarios, 1), "total (h)": round(main + scenarios, 1)})
    table = pd.DataFrame(rows)
    display(table)
    print(f"Remaining: about {table['total (h)'].sum():.0f} GPU hours on this GPU (rough estimate)")
    return table


# ---------------------------------------------------------------------------
# Quality checks
# ---------------------------------------------------------------------------

def _run_config(run_name: str, summary: Dict) -> Dict:
    """Config a finished run was trained with (Scenario 6 runs reuse the Palette main run's config)."""
    if summary.get("scenario") == "sampling_steps":
        cfg = ex.load_yaml(ex.GENERATED_DIR / f"{run_name.split('__')[0]}.yaml")
        cfg["model"]["sampling_steps"] = int(summary["sampling_steps"])
        return cfg
    return ex.load_yaml(ex.GENERATED_DIR / f"{run_name}.yaml")


def plot_history(run_name: str) -> None:
    """Training curves of one run: loss, PSNR, SSIM, LPIPS, and for Pix2Pix the GAN losses."""
    path = ex.HISTORY_DIR / f"{run_name}_history.csv"
    if not path.exists():
        print("No training history (evaluation-only run).")
        return
    history = pd.read_csv(path)
    metrics = history.dropna(subset=["val_psnr"])
    has_gan = "train_d_loss" in history.columns
    fig, axes = plt.subplots(1, 5 if has_gan else 4, figsize=(22 if has_gan else 18, 3.8))

    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], "--", label="validation")
    axes[0].set_title("Loss")
    for ax, metric, title in zip(axes[1:4], ["psnr", "ssim", "lpips"], ["PSNR (dB) ↑", "SSIM ↑", "LPIPS ↓"]):
        ax.plot(metrics["epoch"], metrics[f"val_{metric}"], "o-", label="validation")
        ax.plot(metrics["epoch"], metrics[f"train_{metric}"], ".--", label="train sample")
        ax.set_title(title)
    if has_gan:
        axes[4].plot(history["epoch"], history["train_d_loss"], label="discriminator")
        axes[4].plot(history["epoch"], history["train_g_adv_loss"], label="generator (adversarial)")
        axes[4].set_title("GAN losses")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f"{run_name}: training curves")
    fig.tight_layout()
    plt.show()


@torch.no_grad()
def plot_samples(run_name: str, cfg: Dict, num_samples: int = 6) -> None:
    """Grayscale input, this run's colorization, and the ground truth for evenly spaced test images."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_cfg = cfg["data"]
    test_ds = ColorizationDataset(
        Path(data_cfg["splits_dir"]) / "test.csv", Path(data_cfg["processed_dir"]), int(data_cfg.get("image_size", 256))
    )
    indices = np.linspace(0, len(test_ds) - 1, num_samples, dtype=int)
    L = torch.stack([test_ds[i][0] for i in indices]).to(device)
    ab = torch.stack([test_ds[i][1] for i in indices]).to(device)

    model = load_trained_model(cfg, device)
    predicted = lab_normalized_to_rgb(L, colorize(model, L, int(cfg.get("seed", 42))))
    columns = [
        (((L[:, 0].cpu().numpy() + 1) / 2).clip(0, 1), "grayscale input"),
        (predicted, run_name),
        (lab_normalized_to_rgb(L, ab), "ground truth"),
    ]
    fig, axes = plt.subplots(len(indices), 3, figsize=(9, 3 * len(indices)))
    for row in range(len(indices)):
        for col, (images, title) in enumerate(columns):
            axes[row, col].imshow(images[row], cmap="gray" if col == 0 else None, vmin=0, vmax=1)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(title, fontsize=9)
    fig.tight_layout()
    plt.show()
    del model


def inspect_run(run_name: str, num_samples: int = 6) -> None:
    """Everything needed to judge one run: test metrics, training curves, and sample colorizations."""
    summary = ex.read_summary(run_name)
    if "test_fid" not in summary:
        print(f"{run_name} has not finished yet.")
        return
    display(pd.DataFrame([summary])[[c for c in SUMMARY_COLUMNS if c in summary]])
    plot_history(run_name)
    plot_samples(run_name, _run_config(run_name, summary), num_samples)


def show_model_scenarios(model: str) -> None:
    """One table and one plot per scenario of one model (the default value is its main run)."""
    results = ex.load_results()
    if results.empty:
        print("No results yet.")
        return
    for key in MODEL_SCENARIOS[model]:
        table = ex.scenario_results(results, key, model)
        if len(table) < 2:
            continue  # only the main run so far
        scenario = ex.SCENARIOS[key]
        print(f"Scenario {scenario.number}: {scenario.title}")
        display(table.drop(columns=["method"]))
        ex.plot_scenario(results, key, model=model)
        plt.show()
