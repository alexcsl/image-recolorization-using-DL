---
license: mit
tags:
  - image-to-image
  - image-colorization
  - pytorch
  - onnx
  - unet
  - pix2pix
  - resnet18
---

# Deep Learning Image Colorization (COMP6826001)

Trained CIELAB image colorization checkpoints (`*_best.pt`) and browser-ready ONNX exports (`onnx/*.onnx`) from the BINUS University COMP6826001 Deep Learning Final Project.

- **Live Web Demo**: [Hugging Face Space](https://huggingface.co/spaces/alexcsl10/image-recolorization-dl)
- **Source Code & Experiments**: [GitHub Repository](https://github.com/alexcsl/image-recolorization-using-DL)

## Test-Set Results (COCO 1,200 Images, 256x256)

| Experiment | Architecture | Epochs | PSNR (dB) | SSIM | LPIPS | FID |
|---|---|---:|---:|---:|---:|---:|
| `baseline_cnn_ae` | Baseline CNN AE | 30 | 23.57 | 0.9258 | 0.1839 | 51.36 |
| `e2_unet_resnet18` | U-Net ResNet-18 | 30 | 24.13 | 0.9410 | 0.1646 | 41.29 |
| **`ft_unet_resnet18`** | **U-Net ResNet-18 FT (L1 + LPIPS + Cosine LR)** | **30 + 15** | **24.30** | **0.9413** | **0.1526** | **39.97** |
| `m2_pix2pix` | Pix2Pix PatchGAN | 30 | 22.61 | 0.9132 | 0.1817 | 32.97 |
| **`ft_pix2pix`** | **Pix2Pix FT (L1 + LPIPS + EMA + Cosine LR)** | **30 + 15** | **23.21** | **0.9182** | **0.1672** | **31.55** |
| `m3_palette` | Palette Diffusion (50-step DDIM) | 30 | 12.07 | 0.4869 | 0.5300 | 69.57 |

## Files
- `checkpoints/ft_pix2pix_best.pt`: Fine-tuned Pix2Pix generator + discriminator (best FID: 31.55)
- `checkpoints/ft_unet_resnet18_best.pt`: Fine-tuned U-Net ResNet-18 (best PSNR: 24.30 dB, SSIM: 0.9413, LPIPS: 0.1526)
- `checkpoints/baseline_cnn_ae_best.pt`: Baseline CNN Autoencoder
- `onnx/ft_pix2pix.onnx`, `onnx/ft_unet_resnet18.onnx`, `onnx/baseline_cnn_ae.onnx`: Self-contained ONNX exports (opset 17) for `onnxruntime-web`
