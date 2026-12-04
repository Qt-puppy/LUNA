# LUNA : Low-light Unsupervised Noise Analysis for Crater Detection

End-to-end planetary image processing and crater detection pipeline designed for lunar Permanently Shadowed Regions (PSRs). LUNA pairs a zero-copy C++ `mmap` tiling backend with a deep-learning enhancement cascade (**Destripe-UNet** + **ZERO-DCE**) and **YOLOv8** crater detection, served through a **FastAPI** and **React** dashboard.

## Architecture

```text
Raw Lunar Mosaic (.raw)
        │
        ▼  C++ POSIX mmap + pybind11 (zero-copy 512×512 tiles)
Destripe-UNet (Residual U-Net w/ Bilinear Upsampling)
        │  Removes pushbroom sensor striping
        ▼
ZERO-DCE (7-Layer Zero-Downsampling CNN)
        │  Predicts 8 pixel-wise quadratic LE-curves (A ∈ [-1, 1])
        ▼
YOLOv8 Crater Detector (1024px inference + geometric filtering)
        │
        ▼
FastAPI Backend + React / Tailwind Dashboard (PSNR, MSE, Crater Count)
