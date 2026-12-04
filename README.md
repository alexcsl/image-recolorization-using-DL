# Black-and-White Image Colorization with Deep Learning

Deep Learning Course Final Project
Repository: https://github.com/alexcsl/image-recolorization-using-DL

## Project Overview
Automatic image colorization predicts plausible, natural colors for grayscale photographs by learning semantic object context (sky, skin, foliage, clothing, roads) in **CIELAB** color space:
- **Input**: Lightness channel `L` (`1 × 256 × 256`, normalized to `[-1, 1]`)
- **Target**: Chrominance channels `a, b` (`2 × 256 × 256`, normalized to `[-1, 1]`)
- **Dataset**: **12,000** color images sampled deterministically (`seed=42`) from **MS COCO 2017 (`train2017`)** after filtering out natively grayscale/monochrome images, split **80% Train (9,600) / 10% Val (1,200) / 10% Test (1,200)**.
- **Metrics**: **PSNR** (↑), **SSIM** (↑), **LPIPS** (↓), and **FID** (↓).
  - PSNR, SSIM, and LPIPS compare each colorized image with its original and are averaged over images.
  - FID (Fréchet Inception Distance) compares the distribution of all colorized test images with the distribution of the real ones, using Inception-v3 features from the standard `pytorch-fid` implementation. It rewards colors that look realistic even when they differ from the original. FID is only meaningful over many images, so it is computed once on the full test set (`test_fid`) and not on the validation subsets during training. With 1,200 images it is higher than FID reported on 50,000-image benchmarks, so compare it only between runs of this project.

## Methods (Proposal rev01)

| Role | Method | Model name | Base config |
| --- | --- | --- | --- |
| Baseline | Simple CNN Autoencoder, MSE loss | `baseline_ae` | `configs/baseline.yaml` |
| Method 1 | U-Net with ImageNet-pretrained ResNet-18 encoder, L1 loss | `unet_resnet18` | `configs/e2_unet_resnet18.yaml` |
| Method 2 | Pix2Pix: the Method 1 U-Net as generator + 70×70 PatchGAN discriminator, adversarial + L1 loss | `pix2pix` | `configs/m2_pix2pix.yaml` |
| Method 3 | Palette conditional diffusion model, L2 noise loss, DDIM sampling | `palette` | `configs/m3_palette.yaml` |

Proposal rev01 replaces Colorful Image Colorization (Zhang et al.) with Palette as Method 3 and adds Scenario 6 (DDIM sampling steps).

### Pix2Pix (Method 2)
`src/models/pix2pix.py`:
- **Generator**: the same pretrained ResNet-18 U-Net as Method 1, so the comparison with Method 1 isolates the effect of the adversarial loss.
- **Discriminator**: a PatchGAN that sees `[L, ab]` and scores every 70×70 patch as real or generated.
- **Losses**: discriminator `0.5 · (BCE(D(real), 1) + BCE(D(fake), 0))`; generator `BCE(D(fake), 1) + λ · L1(fake, real)` with `λ = l1_weight = 100` (varied in Scenario 5). Adam uses `β1 = 0.5`, the standard for GANs.
- **Checkpoint**: the validation loss is the generator's L1 loss, which tends to be lowest for the dullest outputs, so Pix2Pix is tested at its final epoch (`select_checkpoint: last`) instead of its lowest-L1 epoch.

### Palette (Method 3)
`src/models/palette.py` frames colorization as iterative denoising of the `ab` channels conditioned on `L`:
- **Denoiser**: U-Net with residual blocks, sinusoidal timestep embedding, and self-attention at 32×32 and in the bottleneck. Input is `[L, noisy ab]` (3 channels) and output is the predicted noise (2 channels).
- **Training**: 1,000-step linear noise schedule (`β` 1e-4 to 0.02). A random timestep is sampled per image and the model minimizes the L2 loss between true and predicted noise. An EMA copy of the weights (`ema_decay: 0.999`) is used for validation, checkpoints, and testing.
- **Inference**: deterministic DDIM sampling (`ddim_eta: 0`) from Gaussian noise. `sampling_steps` sets the number of steps and defaults to 50.
- **Color space**: The original paper uses RGB. This project keeps CIELAB so the input lightness is preserved exactly and the data pipeline matches the other models.
- **Validation**: `val_loss` is the denoising loss with a fixed seed, so epochs are comparable. Validation PSNR, SSIM, and LPIPS use DDIM sampling on the first `val_metric_samples` (256) images to keep training time bounded. Test metrics, including FID, always use the full test set.

## Experiments

Every main run uses the proposal's defaults: **Adam, learning rate 2e-4, batch size 16, 30 epochs**. Each scenario changes exactly one setting:

| # | Setting | Values (default in bold) | Models | Run name example |
| --- | --- | --- | --- | --- |
| 1 | Learning rate | 1e-3, **2e-4**, 1e-4 | Baseline, U-Net | `e2_unet_resnet18__lr_0.001` |
| 2 | Batch size | 8, **16**, 32 | Baseline, U-Net | `baseline_cnn_ae__batch_size_32` |
| 3 | Optimizer | **Adam**, AdamW, SGD (momentum 0.9) | Baseline, U-Net | `baseline_cnn_ae__optimizer_sgd` |
| 4 | Epochs | 20, **30**, 50 | Baseline, U-Net | `e2_unet_resnet18__epochs_50` |
| 5 | L1 weight | 10, 50, **100** | Pix2Pix | `m2_pix2pix__l1_weight_10` |
| 6 | DDIM sampling steps | **50**, 100, 250 | Palette | `m3_palette__sampling_steps_250` |

Scenarios 1–4 run on the Baseline and Method 1 only: on Pix2Pix and Palette they would cost several times more GPU time, so the general hyperparameter study uses the two faster models, and the two heavier models get their method-specific scenarios (5 and 6).

That is 4 main runs + 16 runs for Scenarios 1–4 + 2 for Scenario 5 + 2 for Scenario 6 = **24 runs**. The default value of each scenario is the main run itself and is not trained twice. Scenario 6 only changes inference, so it re-tests the trained Palette checkpoint. The 50-epoch run of Scenario 4 continues from the finished 30-epoch main run: there is no learning-rate schedule, so epochs 31–50 are the same as in a 50-epoch run from scratch.

`src/experiments.py` defines these runs. For every run it writes a config to `configs/generated/` and calls `src/train.py`; finished runs are skipped and interrupted runs continue from their last epoch, so the same command can be repeated until everything is done.

---

## Training on Google Colab (main workflow)

All training runs on Google Colab with [`notebooks/03_train_on_colab.ipynb`](notebooks/03_train_on_colab.ipynb):

1. Open it in Colab: https://colab.research.google.com/github/alexcsl/image-recolorization-using-DL/blob/rev01-palette-diffusion/notebooks/03_train_on_colab.ipynb
2. Select **Runtime → Change runtime type → GPU** and run the setup cells (steps 0–6): GPU check, Google Drive, clone, dataset download (cached as a zip on Drive), the run overview, and a one-step check of every model with an estimate of the remaining GPU hours.
3. Work through one section per model (A Baseline, B U-Net, C Pix2Pix, D Palette). Each has four cells:
   - **train the main run** (`nt.train_main`),
   - **check its quality**: test metrics, training curves, and colorized test images (`nt.inspect_run`), with notes on what a good result looks like for that model,
   - **train its scenarios** once the main run looks right (`nt.train_scenarios`),
   - **view the scenario tables and plots** (`nt.show_model_scenarios`).
4. When a session ends, run the setup cells again and continue in the same section: finished runs are skipped and an interrupted run continues from its last epoch. `nt.reset_run(name)` retrains a run from scratch.
5. Section E compares the four methods (curves, comparison grid, scenario plots); section G writes `colorization_results.zip` to Drive. Unzip it at the repository root, view it with [`notebooks/02_baseline_and_experiments.ipynb`](notebooks/02_baseline_and_experiments.ipynb), and commit `results/`.

The helpers live in `src/notebook_tools.py`; they call the same runner (`src/experiments.py`) and training script (`src/train.py`) as the command line.

## Repository Structure
```text
.
├── configs/
│   ├── baseline.yaml               # Baseline main run: Simple CNN Autoencoder (MSE)
│   ├── e2_unet_resnet18.yaml       # Method 1 main run: U-Net + pretrained ResNet-18 encoder (L1)
│   ├── m2_pix2pix.yaml             # Method 2 main run: Pix2Pix (adversarial + 100 * L1)
│   ├── m3_palette.yaml             # Method 3 main run: Palette diffusion (L2 noise loss, DDIM 50 steps)
│   ├── e1_lr_1e3.yaml, e3_unet_weight_decay.yaml, e4_unet_bs32.yaml   # earlier local experiments
│   └── generated/                  # configs written by src/experiments.py (not committed)
├── data/
│   └── splits/                     # Committed reproducible manifests (train/val/test.csv)
├── notebooks/
│   ├── 01_eda_and_data_prep.ipynb          # EDA, preprocessing & split verification
│   ├── 02_baseline_and_experiments.ipynb   # Results: main comparison, curves, grid, scenario tables & plots
│   └── 03_train_on_colab.ipynb             # Google Colab: train and check each model, then its scenarios
├── results/
│   ├── history/                    # Per-epoch CSV logs & per-run JSON summaries
│   ├── plots/                      # EDA charts, loss & metric curves, scenario plots
│   ├── samples/                    # Side-by-side test-set colorization grids
│   ├── metrics_summary.csv         # Consolidated results table (one row per run)
│   └── pilot/                      # Early 1,200-image pilot (Baseline and E1, 5 epochs)
├── scripts/
│   └── prepare_dataset.py          # Reproducible COCO 2017 downloader & splitter
├── src/
│   ├── dataset.py                  # CIELAB PyTorch Dataset + horizontal flip augmentation
│   ├── metrics.py                  # PSNR, SSIM, LPIPS, FID evaluator
│   ├── models/
│   │   ├── baseline_ae.py          # Simple CNN Autoencoder (no skip, no pretrained)
│   │   ├── unet_resnet18.py        # U-Net with ImageNet-pretrained ResNet-18 encoder
│   │   ├── pix2pix.py              # Pix2Pix: U-Net generator + PatchGAN discriminator
│   │   └── palette.py              # Palette: attention U-Net denoiser + DDIM sampler
│   ├── experiments.py              # The 24 planned runs: planning, running, reporting
│   ├── notebook_tools.py           # Per-model train / inspect / scenario helpers for the Colab notebook
│   ├── train.py                    # Train + test one run (regression, GAN, or diffusion)
│   ├── evaluate.py                 # Curve plots + qualitative comparison grid
│   └── utils.py                    # Seeding, CIELAB<->RGB transforms, param counter
├── requirements.txt
└── README.md
```

---

## Command Reference

The Colab notebook runs these commands; they also work on any machine with an NVIDIA GPU.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python scripts/prepare_dataset.py --from-splits          # download the 12,000 images
```

```bash
python -m src.experiments --dry-run                      # list all 24 runs and their status
python -m src.experiments                                # run every unfinished run
python -m src.experiments --models pix2pix --scenarios main l1_weight
python -m src.experiments --set data.num_workers=2       # override a setting in every run
python -m src.experiments --report                       # scenario tables + results/plots/scenario*.png
```

```bash
python -m src.train --config configs/m2_pix2pix.yaml --resume                      # one run
python -m src.train --config configs/m3_palette.yaml --eval-only --sampling-steps 250
python -m src.evaluate --configs configs/generated/baseline_cnn_ae.yaml configs/generated/m2_pix2pix.yaml
```

- Each epoch writes `checkpoints/<run>_last.pt`; `--resume` continues from it.
- The selected checkpoint is `checkpoints/<run>_best.pt` (lowest validation loss, or the last epoch for Pix2Pix).
- `--eval-only` re-tests the selected checkpoint, for example to add FID to a run trained before FID existed.

## Earlier Results

Before rev01, Baseline, E1 (learning rate 1e-3), and E2 (U-Net ResNet-18) were trained locally for 30 epochs; their rows in `results/metrics_summary.csv` have no FID or scenario column and are replaced when the Colab notebook retrains the main runs. E3 (weight decay 1e-4) and E4 (batch size 32) configs from that phase are kept for reference; Scenario 2 of the runner covers batch size 32.

## Initial Pilot

Baseline and E1 completed five epochs on a shared 1,200-image COCO split (960 train, 120 validation, 120 test). The [pilot metrics](results/pilot/results/metrics_summary.csv), [loss curves](results/pilot/results/plots/train_val_loss_curves.png), and [metric curves](results/pilot/results/plots/val_metrics_comparison.png) document this smaller run.

To download the exact pilot images from the repository root:

```bash
python scripts/prepare_dataset.py --from-splits --splits-dir results/pilot/splits
```

## Team Git Workflow
1. Create a feature branch for new experiments or models.
2. Train on Colab with `notebooks/03_train_on_colab.ipynb`.
3. Unzip `colorization_results.zip` from Drive at the repository root and commit `results/` (never commit `data/processed_256/`, `checkpoints/`, or `configs/generated/`).
4. Open a Pull Request into `main`.
