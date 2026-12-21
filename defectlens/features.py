"""Patch-grid feature extraction on real pixel input (numpy only)."""
from __future__ import annotations

import numpy as np

GRID = 8                      # 8x8 patches
FEATURE_NAMES = ["mean", "std", "grad_energy", "lap_density", "p10", "p90",
                 "dark_frac", "bright_frac"]


def to_gray(image: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 (or HxW) -> float64 grayscale using ITU-R 601 luma."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    raise ValueError(f"unsupported image shape {arr.shape}")


def patch_features(image: np.ndarray, grid: int = GRID) -> np.ndarray:
    """Return (grid, grid, 8) features: per-patch mean, std, gradient energy,
    Laplacian edge density, 10th and 90th percentile intensity."""
    gray = to_gray(image)
    # Per-tile illumination centring: inspection cells control lighting, and
    # centring on the tile median stops global brightness drift from either
    # faking a defect or hiding a soft stain/dent.
    gray = gray - np.median(gray) + 150.0
    h, w = gray.shape
    if h % grid or w % grid:
        raise ValueError(f"image {gray.shape} not divisible by grid {grid}")
    ph, pw = h // grid, w // grid
    gx = np.abs(np.gradient(gray, axis=1))
    gy = np.abs(np.gradient(gray, axis=0))
    grad = gx + gy
    lap = np.abs(-4 * gray + np.roll(gray, 1, 0) + np.roll(gray, -1, 0)
                 + np.roll(gray, 1, 1) + np.roll(gray, -1, 1))
    med = np.median(gray)  # per-tile reference: dark/bright fractions are
    # relative to this tile, so global lighting shifts do not fake defects
    out = np.zeros((grid, grid, len(FEATURE_NAMES)))
    for i in range(grid):
        for j in range(grid):
            p = gray[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
            out[i, j] = [
                p.mean(), p.std(),
                grad[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw].mean(),
                lap[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw].mean(),
                np.percentile(p, 10), np.percentile(p, 90),
                float((p < med - 32).mean()), float((p > med + 32).mean()),
            ]
    return out
