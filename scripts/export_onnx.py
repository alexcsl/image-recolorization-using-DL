"""
Export trained colorization checkpoints (`*_best.pt`) to ONNX for browser inference (onnxruntime-web).

Usage:
    python scripts/export_onnx.py --out-dir onnx_models
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from src.models import build_model

DEFAULT_MODELS = [
    ("ft_pix2pix", Path("configs/ft_pix2pix.yaml")),
    ("ft_unet_resnet18", Path("configs/ft_unet_resnet18.yaml")),
    ("baseline_cnn_ae", Path("configs/baseline.yaml")),
]


def export_one(name: str, cfg_path: Path, ckpt_dir: Path, out_dir: Path) -> Path:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ckpt_path = ckpt_dir / f"{cfg['experiment_name']}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    model = build_model(cfg["model"]).cpu()
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()

    # For Pix2Pix, export only the generator (discriminator is training-only).
    export_mod = model.generator if getattr(model, "is_gan", False) else model
    export_mod.eval()

    dummy_L = torch.zeros(1, 1, 256, 256, dtype=torch.float32)
    out_path = out_dir / f"{name}.onnx"
    torch.onnx.export(
        export_mod,
        dummy_L,
        str(out_path),
        input_names=["L"],
        output_names=["ab"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"[ONNX] Exported {name} -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export colorization models to ONNX.")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out-dir", type=Path, default=Path("onnx_models"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, cfg_path in DEFAULT_MODELS:
        export_one(name, cfg_path, args.ckpt_dir, args.out_dir)


if __name__ == "__main__":
    main()
