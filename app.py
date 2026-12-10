"""
Interactive Deep Learning Image Colorization Demo (COMP6826001 Final Project).

Run locally:
    streamlit run app.py
"""

import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.evaluate import colorize
from src.models import build_model
from src.utils import rgb_to_lab_normalized

CHECKPOINT_DIR = Path("checkpoints")
RESULTS_DIR = Path("results")
HF_MODEL_REPO = "alexcsl10/image-recolorization-dl"
HF_AVAILABLE_CKPTS = {"ft_pix2pix_best.pt", "ft_unet_resnet18_best.pt", "baseline_cnn_ae_best.pt"}

MODEL_CATALOG: Dict[str, Dict[str, str]] = {
    "Pix2Pix Fine-Tuned (Best Realism - FID 31.55)": {
        "config": "configs/ft_pix2pix.yaml",
        "tag": "Best FID & vivid realism (L1 + LPIPS + PatchGAN + EMA)",
    },
    "U-Net ResNet-18 Fine-Tuned (Best Fidelity - PSNR 24.30 dB)": {
        "config": "configs/ft_unet_resnet18.yaml",
        "tag": "Best PSNR, SSIM & LPIPS (L1 + LPIPS + Cosine LR)",
    },
    "Pix2Pix (30-epoch Main)": {
        "config": "configs/m2_pix2pix.yaml",
        "tag": "Conditional GAN before fine-tuning (FID 32.97)",
    },
    "U-Net ResNet-18 (30-epoch Main)": {
        "config": "configs/e2_unet_resnet18.yaml",
        "tag": "Pretrained ResNet-18 U-Net before fine-tuning (PSNR 24.13 dB)",
    },
    "Baseline CNN Autoencoder (30-epoch)": {
        "config": "configs/baseline.yaml",
        "tag": "Simple encoder-decoder without skip connections (PSNR 23.57 dB)",
    },
    "Palette Diffusion (30-epoch, 50-step DDIM)": {
        "config": "configs/m3_palette.yaml",
        "tag": "Conditional diffusion baseline (under-converged at 30 epochs)",
    },
}


def load_cfg(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def checkpoint_path_for(cfg: Dict) -> Path:
    return CHECKPOINT_DIR / f"{cfg['experiment_name']}_best.pt"


@st.cache_resource(show_spinner=False)
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner="Loading model checkpoint...")
def load_cached_model(config_path: str) -> Tuple[torch.nn.Module, Dict]:
    cfg = load_cfg(config_path)
    ckpt_path = checkpoint_path_for(cfg)
    if not ckpt_path.exists() and ckpt_path.name in HF_AVAILABLE_CKPTS:
        from huggingface_hub import hf_hub_download
        ckpt_path = Path(hf_hub_download(repo_id=HF_MODEL_REPO, filename=f"checkpoints/{ckpt_path.name}"))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    device = get_device()
    model = build_model(cfg["model"]).to(device)
    saved = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(saved["model_state_dict"])
    return model.eval(), cfg


def colorize_full_resolution(
    rgb_uint8: np.ndarray,
    model: torch.nn.Module,
    cfg: Dict,
    preserve_resolution: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Colorize an RGB (or grayscale-as-RGB) uint8 image.

    When `preserve_resolution` is True, the model predicts `ab` at 256x256, then `ab` is
    upsampled smoothly and combined with the original full-resolution L channel so sharp
    edges and textures are preserved.
    """
    device = get_device()
    orig_h, orig_w = rgb_uint8.shape[:2]
    image_size = int(cfg["data"].get("image_size", 256))

    rgb_256 = cv2.resize(rgb_uint8, (image_size, image_size), interpolation=cv2.INTER_AREA)
    L_256_norm, _ = rgb_to_lab_normalized(rgb_256)
    L_tensor = torch.from_numpy(L_256_norm).unsqueeze(0).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    pred_ab_norm = colorize(model, L_tensor, int(cfg.get("seed", 42)))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    ab_256 = (pred_ab_norm[0].detach().cpu().float().numpy().transpose(1, 2, 0) * 128.0).clip(-127.0, 127.0)

    if preserve_resolution:
        orig_lab = cv2.cvtColor(rgb_uint8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        L_full = orig_lab[:, :, 0]
        ab_full = cv2.resize(ab_256, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
        lab_out = np.concatenate([L_full[:, :, None], ab_full], axis=2).astype(np.float32)
        gray_vis = np.clip(L_full / 100.0 * 255.0, 0, 255).astype(np.uint8)
    else:
        L_256 = np.clip((L_256_norm + 1.0) * 50.0, 0.0, 100.0)
        lab_out = np.concatenate([L_256[:, :, None], ab_256], axis=2).astype(np.float32)
        gray_vis = np.clip(L_256 / 100.0 * 255.0, 0, 255).astype(np.uint8)

    rgb_out = np.clip(cv2.cvtColor(lab_out, cv2.COLOR_LAB2RGB), 0.0, 1.0)
    return (rgb_out * 255.0).round().astype(np.uint8), gray_vis, elapsed_ms


def is_color_image(rgb_uint8: np.ndarray) -> bool:
    diff_rg = np.abs(rgb_uint8[:, :, 0].astype(np.int16) - rgb_uint8[:, :, 1].astype(np.int16)).mean()
    diff_gb = np.abs(rgb_uint8[:, :, 1].astype(np.int16) - rgb_uint8[:, :, 2].astype(np.int16)).mean()
    return (diff_rg + diff_gb) > 2.0


def to_png_bytes(img_uint8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_uint8).save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="Deep Learning Image Colorization",
        layout="wide",
    )

    st.title("Deep Learning Image Colorization")
    st.caption("COMP6826001 Final Project | CIELAB Colorization: Baseline CNN AE, U-Net ResNet-18, Pix2Pix, and Palette Diffusion")

    available_models = []
    missing_models = []
    for label, meta in MODEL_CATALOG.items():
        cfg = load_cfg(meta["config"])
        ckpt = checkpoint_path_for(cfg)
        if ckpt.exists() or ckpt.name in HF_AVAILABLE_CKPTS:
            available_models.append(label)
        else:
            missing_models.append((label, str(ckpt)))

    with st.sidebar:
        st.header("Settings")
        device = get_device()
        st.write(f"Compute device: **{device.type.upper()}**" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
        preserve_res = st.checkbox("Preserve original resolution (HD L-channel)", value=True)
        compare_mode = st.radio("Mode", ["Single model", "Compare multiple models"])

        if available_models:
            if compare_mode == "Single model":
                selected_labels = [st.selectbox("Model", available_models, index=0)]
            else:
                default_sel = available_models[: min(3, len(available_models))]
                selected_labels = st.multiselect("Models to compare", available_models, default=default_sel)
        else:
            selected_labels = []
            st.warning("No local checkpoints found in `checkpoints/`. Place `*_best.pt` files in `checkpoints/` to run live inference.")

        if missing_models:
            with st.expander(f"Unavailable checkpoints ({len(missing_models)})"):
                for lbl, p in missing_models:
                    st.write(f"- {lbl}: `{p}`")

    tab_demo, tab_results = st.tabs(["Colorize Image", "Experiment Results & Benchmarks"])

    with tab_demo:
        uploaded = st.file_uploader(
            "Upload a grayscale or color photo (JPG, PNG, WebP)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded is None:
            st.info("Upload any image above to run live colorization. If you upload a color photo, the app automatically strips its color (CIELAB L channel) so you can compare the prediction against ground truth with live PSNR and SSIM.")
        elif not selected_labels:
            st.error("Select at least one available model in the sidebar.")
        else:
            pil_img = Image.open(uploaded).convert("RGB")
            rgb_input = np.array(pil_img)
            has_gt = is_color_image(rgb_input)

            results_out: List[Tuple[str, np.ndarray, np.ndarray, float, Optional[float], Optional[float]]] = []
            for label in selected_labels:
                meta = MODEL_CATALOG[label]
                model, cfg = load_cached_model(meta["config"])
                pred_rgb, gray_vis, ms = colorize_full_resolution(rgb_input, model, cfg, preserve_resolution=preserve_res)

                psnr_val, ssim_val = None, None
                if has_gt:
                    gt_cmp = rgb_input if preserve_res else cv2.resize(rgb_input, (pred_rgb.shape[1], pred_rgb.shape[0]), interpolation=cv2.INTER_AREA)
                    gt_f = gt_cmp.astype(np.float32) / 255.0
                    pred_f = pred_rgb.astype(np.float32) / 255.0
                    psnr_val = float(peak_signal_noise_ratio(gt_f, pred_f, data_range=1.0))
                    ssim_val = float(structural_similarity(gt_f, pred_f, channel_axis=2, data_range=1.0))
                results_out.append((label, pred_rgb, gray_vis, ms, psnr_val, ssim_val))

            cols_count = 1 + len(results_out) + (1 if has_gt else 0)
            cols = st.columns(cols_count)

            with cols[0]:
                st.image(results_out[0][2], caption="Grayscale Input (L)", use_container_width=True)

            for idx, (label, pred_rgb, _, ms, psnr_val, ssim_val) in enumerate(results_out, start=1):
                short_name = label.split(" (")[0]
                with cols[idx]:
                    st.image(pred_rgb, caption=short_name, use_container_width=True)
                    metric_parts = [f"Inference: {ms:.0f} ms"]
                    if psnr_val is not None and ssim_val is not None:
                        metric_parts.append(f"PSNR: {psnr_val:.2f} dB")
                        metric_parts.append(f"SSIM: {ssim_val:.4f}")
                    st.caption(" | ".join(metric_parts))
                    st.download_button(
                        label=f"Download {short_name} PNG",
                        data=to_png_bytes(pred_rgb),
                        file_name=f"colorized_{short_name.lower().replace(' ', '_')}.png",
                        mime="image/png",
                        key=f"dl_{idx}",
                    )

            if has_gt:
                with cols[-1]:
                    st.image(rgb_input, caption="Original (Ground Truth)", use_container_width=True)

    with tab_results:
        summary_path = RESULTS_DIR / "metrics_summary.csv"
        if summary_path.exists():
            st.subheader("Quantitative Benchmark Summary (COCO 1,200-Image Test Set)")
            df = pd.read_csv(summary_path)
            cols_show = [
                c for c in [
                    "experiment_name", "model", "scenario", "epochs", "lr",
                    "train_time_min", "test_psnr", "test_ssim", "test_lpips", "test_fid",
                ] if c in df.columns
            ]
            st.dataframe(df[cols_show], use_container_width=True, hide_index=True)

        grid_ft = RESULTS_DIR / "samples" / "comparison_grid_finetune.png"
        grid_main = RESULTS_DIR / "samples" / "comparison_grid.png"
        if grid_ft.exists():
            st.subheader("Before vs. After Fine-Tuning (U-Net ResNet-18 & Pix2Pix)")
            st.image(str(grid_ft), use_container_width=True)
        if grid_main.exists():
            st.subheader("4-Model Main Comparison (Baseline, U-Net, Pix2Pix, Palette)")
            st.image(str(grid_main), use_container_width=True)

        c1, c2 = st.columns(2)
        loss_plot = RESULTS_DIR / "plots" / "train_val_loss_curves.png"
        metric_plot = RESULTS_DIR / "plots" / "val_metrics_comparison.png"
        if loss_plot.exists():
            with c1:
                st.image(str(loss_plot), caption="Training vs. Validation Loss", use_container_width=True)
        if metric_plot.exists():
            with c2:
                st.image(str(metric_plot), caption="Validation PSNR / SSIM / LPIPS", use_container_width=True)


if __name__ == "__main__":
    main()
