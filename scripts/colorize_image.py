"""
Colorize any real image (grayscale or color) with one or more trained checkpoints and save a
side-by-side comparison grid.

Usage:
    python scripts/colorize_image.py --image path/to/photo.jpg
    python scripts/colorize_image.py --image path/to/photo.jpg \
        --configs configs/baseline.yaml configs/e2_unet_resnet18.yaml configs/m2_pix2pix.yaml configs/m3_palette.yaml \
        --labels "Baseline" "U-Net ResNet-18" "Pix2Pix" "Palette" \
        --out results/samples/custom_comparison.png
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.evaluate import colorize, load_trained_model, load_yaml
from src.utils import lab_normalized_to_rgb, rgb_to_lab_normalized

DEFAULT_CONFIGS = [
    Path("configs/baseline.yaml"),
    Path("configs/e2_unet_resnet18.yaml"),
    Path("configs/m2_pix2pix.yaml"),
    Path("configs/m3_palette.yaml"),
]
DEFAULT_LABELS = ["Baseline", "U-Net ResNet-18", "Pix2Pix", "Palette"]


def load_image_rgb(path: Path, image_size: int) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)


@torch.no_grad()
def run(image_path: Path, config_paths: List[Path], labels: List[str], out_path: Path, image_size: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rgb = load_image_rgb(image_path, image_size)
    L_np, _ = rgb_to_lab_normalized(rgb)
    L = torch.from_numpy(L_np).unsqueeze(0).to(device)

    gray = ((L[0, 0].cpu().numpy() + 1.0) * 0.5).clip(0.0, 1.0)
    columns = [gray]
    titles = ["Grayscale (L)"]

    for cfg_path, label in zip(config_paths, labels):
        cfg = load_yaml(cfg_path)
        model = load_trained_model(cfg, device)
        pred_ab = colorize(model, L, int(cfg.get("seed", 42)))
        columns.append(lab_normalized_to_rgb(L, pred_ab)[0])
        titles.append(label)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    columns.append(rgb.astype(np.float32) / 255.0)
    titles.append("Original")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(columns), figsize=(3.2 * len(columns), 3.6))
    for i, (ax, img, title) in enumerate(zip(axes, columns, titles)):
        ax.imshow(img, cmap="gray" if i == 0 else None, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.suptitle(f"Real-Image Colorization: {image_path.name}", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved comparison -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colorize a real image across trained models.")
    parser.add_argument("--image", type=Path, required=True, help="Input image path (RGB or grayscale).")
    parser.add_argument("--configs", nargs="+", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--labels", nargs="+", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("results/samples/custom_comparison.png"))
    args = parser.parse_args()

    labels = args.labels if args.labels and len(args.labels) == len(args.configs) else (
        DEFAULT_LABELS if args.configs == DEFAULT_CONFIGS else [load_yaml(p)["experiment_name"] for p in args.configs]
    )
    run(args.image, args.configs, labels, args.out, args.image_size)


if __name__ == "__main__":
    main()
