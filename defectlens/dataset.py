"""Seeded synthetic-but-realistic brushed-metal surface tiles.

IMPORTANT HONESTY NOTE: every image here is SYNTHETIC, generated in code with
numpy/Pillow. It imitates brushed metal texture and common industrial defect
shapes so the detector can be developed and measured end-to-end, but it is
NOT factory data and results do not transfer automatically to a real line.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TILE = 128
HOLE_CENTERS = [(32, 32), (96, 32), (32, 96), (96, 96)]  # (x, y), drilled holes
HOLE_R = 7
DEFECT_TYPES = ["scratch", "dent", "stain", "crack", "missing_hole", "extra_hole"]


@dataclass
class Tile:
    image: np.ndarray          # uint8 HxWx3
    label: int                 # 0 normal, 1 defect
    defect_type: str           # "normal" or one of DEFECT_TYPES
    mask: np.ndarray           # bool HxW ground-truth defect mask
    severity: float = 1.0      # 1.0 standard, ~0.45 subtle


def _base_tile(rng: np.random.Generator) -> np.ndarray:
    """Brushed-metal grayscale field: low-freq gradient + horizontal brushing
    lines + per-pixel sensor noise, then the four drilled holes."""
    base = rng.uniform(138, 162)
    gx = rng.uniform(-14, 14) * np.linspace(-0.5, 0.5, TILE)[None, :]
    gy = rng.uniform(-10, 10) * np.linspace(-0.5, 0.5, TILE)[:, None]
    # brushing: per-row offsets, smoothed vertically so lines streak
    rows = rng.normal(0, 5.0, TILE + 8)
    rows = np.convolve(rows, np.ones(5) / 5, mode="same")[4:4 + TILE]
    streak = rng.normal(0, 2.5, (TILE, TILE))
    streak = np.apply_along_axis(
        lambda r: np.convolve(r, np.ones(9) / 9, mode="same"), 1, streak)
    noise = rng.normal(0, 4.5, (TILE, TILE))
    img = base + gx + gy + rows[:, None] + streak + noise
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    for cx, cy in HOLE_CENTERS:
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        img[d <= HOLE_R] = rng.uniform(38, 55)          # dark hole interior
        ring = (d > HOLE_R) & (d <= HOLE_R + 1.6)
        img[ring] += rng.uniform(18, 30)                # bright chamfer ring
    return img


def _to_rgb(gray: np.ndarray, rng: np.random.Generator,
            tint: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    rgb = np.stack([gray + tint[0], gray + tint[1], gray + tint[2]], axis=-1)
    rgb += rng.normal(0, 1.2, rgb.shape)  # slight per-channel sensor noise
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _line_mask(rng, length, jagged=0.0):
    """Random line segment mask (scratch/crack geometry)."""
    x0, y0 = rng.uniform(18, TILE - 18, 2)
    ang = rng.uniform(0, np.pi)
    steps = int(length)
    xs = x0 + np.cos(ang) * np.arange(steps)
    ys = y0 + np.sin(ang) * np.arange(steps)
    if jagged:
        ys = ys + np.cumsum(rng.normal(0, jagged, steps))
        xs = xs + np.cumsum(rng.normal(0, jagged * 0.4, steps))
    mask = np.zeros((TILE, TILE), bool)
    for x, y in zip(xs, ys):
        xi, yi = int(round(x)), int(round(y))
        if 1 <= xi < TILE - 1 and 1 <= yi < TILE - 1:
            mask[yi, xi] = True
    return mask


def _blob(rng, r_lo, r_hi):
    cx, cy = rng.uniform(24, TILE - 24, 2)
    r = rng.uniform(r_lo, r_hi)
    yy, xx = np.mgrid[0:TILE, 0:TILE]
    d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r ** 2)
    falloff = np.exp(-d2)
    return falloff, falloff > 0.35


def make_tile(rng: np.random.Generator, defect_type: str = "normal",
              severity: float = 1.0) -> Tile:
    gray = _base_tile(rng)
    mask = np.zeros((TILE, TILE), bool)
    tint = (0.0, 0.0, 0.0)
    s = severity
    if defect_type == "scratch":
        m = _line_mask(rng, rng.uniform(45, 100))
        m = m | np.roll(m, 1, axis=0)
        gray[m] += rng.choice([-1, 1]) * rng.uniform(42, 62) * s
        mask = m
    elif defect_type == "crack":
        m = _line_mask(rng, rng.uniform(40, 85), jagged=1.1)
        gray[m] -= rng.uniform(48, 70) * s
        mask = m
    elif defect_type == "dent":
        fall, m = _blob(rng, 8, 15)
        gray -= fall * rng.uniform(38, 55) * s
        gray += np.roll(fall, 3, axis=1) * rng.uniform(10, 18) * s  # rim light
        mask = m
    elif defect_type == "stain":
        fall, m = _blob(rng, 14, 24)
        gray -= fall * rng.uniform(22, 34) * s
        tint = (10 * s, 4 * s, -8 * s)  # warm discolouration
        mask = m
    elif defect_type == "missing_hole":
        cx, cy = HOLE_CENTERS[rng.integers(0, len(HOLE_CENTERS))]
        yy, xx = np.mgrid[0:TILE, 0:TILE]
        m = (xx - cx) ** 2 + (yy - cy) ** 2 <= (HOLE_R + 2) ** 2
        # refill with plain texture at local base level
        gray[m] = np.median(gray) + rng.normal(0, 4.5, m.sum())
        mask = m
    elif defect_type == "extra_hole":
        while True:
            cx, cy = rng.uniform(20, TILE - 20, 2)
            if all((cx - hx) ** 2 + (cy - hy) ** 2 > 28 ** 2
                   for hx, hy in HOLE_CENTERS):
                break
        yy, xx = np.mgrid[0:TILE, 0:TILE]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        gray[d <= HOLE_R] = rng.uniform(38, 55)
        mask = d <= HOLE_R
    elif defect_type != "normal":
        raise ValueError(f"unknown defect_type {defect_type!r}")
    return Tile(_to_rgb(gray, rng, tint), 0 if defect_type == "normal" else 1,
                defect_type, mask, severity)


def generate_dataset(seed: int = 20261221, n_train_normal: int = 120,
                     n_val_each: int = 40, n_test_each: int = 60):
    """Deterministic train/val/test split. Train = normal only (reference
    model); val/test balanced normal vs defect, defect types round-robin,
    ~30% of defects subtle (severity 0.45) to create honest hard cases."""
    rng = np.random.default_rng(seed)

    def defects(n):
        out = []
        for i in range(n):
            sev = 0.45 if rng.random() < 0.30 else 1.0
            out.append(make_tile(rng, DEFECT_TYPES[i % len(DEFECT_TYPES)], sev))
        return out

    train = [make_tile(rng) for _ in range(n_train_normal)]
    val = [make_tile(rng) for _ in range(n_val_each)] + defects(n_val_each)
    test = [make_tile(rng) for _ in range(n_test_each)] + defects(n_test_each)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test
