"""Pillow-only rendering: heatmap overlays, ROC + score charts, CLI capture.
Every number drawn comes from the real evaluation run."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]


def font(size: int):
    for p in _FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def heatmap_overlay(image: np.ndarray, patch_scores: np.ndarray,
                    boxes: list[dict], title: str, scale: int = 3) -> Image.Image:
    """Tile + red heat from patch scores + green localisation boxes."""
    h, w = image.shape[:2]
    grid = patch_scores.shape[0]
    heat = np.zeros((h, w))
    ph, pw = h // grid, w // grid
    norm = np.clip((patch_scores - 1.5) / 6.0, 0, 1)
    for i in range(grid):
        for j in range(grid):
            heat[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw] = norm[i, j]
    base = image.astype(float)
    out = base.copy()
    out[..., 0] = base[..., 0] * (1 - 0.75 * heat) + 255 * 0.75 * heat
    out[..., 1] = base[..., 1] * (1 - 0.75 * heat)
    out[..., 2] = base[..., 2] * (1 - 0.75 * heat)
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).resize(
        (w * scale, h * scale), Image.NEAREST)
    canvas = Image.new("RGB", (w * scale, h * scale + 34), (18, 22, 30))
    canvas.paste(img, (0, 34))
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), title, fill=(240, 244, 248), font=font(16))
    for b in boxes:
        d.rectangle([b["x0"] * scale, b["y0"] * scale + 34,
                     b["x1"] * scale - 1, b["y1"] * scale + 33],
                    outline=(46, 230, 120), width=3)
    return canvas


def _chart_canvas(w=760, h=520, title=""):
    img = Image.new("RGB", (w, h), (18, 22, 30))
    d = ImageDraw.Draw(img)
    d.text((24, 16), title, fill=(240, 244, 248), font=font(20))
    return img, d


def roc_chart(fpr, tpr, auc: float) -> Image.Image:
    img, d = _chart_canvas(title=f"DefectLens ROC curve  (AUC = {auc:.3f}, synthetic test set)")
    x0, y0, x1, y1 = 80, 70, 700, 450
    d.rectangle([x0, y0, x1, y1], outline=(90, 100, 115), width=2)
    d.line([x0, y1, x1, y0], fill=(90, 100, 115), width=1)  # chance diagonal
    pts = [(x0 + f * (x1 - x0), y1 - t * (y1 - y0)) for f, t in zip(fpr, tpr)]
    d.line(pts, fill=(251, 191, 36), width=4)
    d.text((x0, y1 + 12), "False positive rate", fill=(180, 190, 200), font=font(15))
    d.text((16, y0), "TPR", fill=(180, 190, 200), font=font(15))
    d.text((x1 - 190, y1 - 34), f"AUC {auc:.3f}", fill=(251, 191, 36), font=font(22))
    return img


def score_chart(normal_scores, defect_scores, threshold: float) -> Image.Image:
    img, d = _chart_canvas(title="Anomaly score distribution (test set, synthetic tiles)")
    x0, y0, x1, y1 = 80, 70, 700, 450
    d.rectangle([x0, y0, x1, y1], outline=(90, 100, 115), width=2)
    all_s = np.concatenate([normal_scores, defect_scores])
    bins = np.linspace(0, max(all_s.max(), threshold) * 1.05, 25)
    hn, _ = np.histogram(normal_scores, bins)
    hd, _ = np.histogram(defect_scores, bins)
    peak = max(hn.max(), hd.max(), 1)
    bw = (x1 - x0) / len(hn)
    for k in range(len(hn)):
        for count, colour, off in ((hn[k], (56, 189, 248), 0),
                                   (hd[k], (248, 113, 113), bw / 2)):
            bh = count / peak * (y1 - y0 - 20)
            d.rectangle([x0 + k * bw + off, y1 - bh,
                         x0 + k * bw + off + bw / 2 - 1, y1], fill=colour)
    tx = x0 + threshold / bins[-1] * (x1 - x0)
    d.line([tx, y0, tx, y1], fill=(251, 191, 36), width=3)
    d.text((tx + 6, y0 + 6), f"threshold {threshold:.2f}",
           fill=(251, 191, 36), font=font(16))
    d.text((x0, y1 + 12), "normal (blue)   defect (red)   score ->",
           fill=(180, 190, 200), font=font(15))
    return img


def cli_capture(lines: list[str], width: int = 980) -> Image.Image:
    lh = 24
    img = Image.new("RGB", (width, lh * len(lines) + 36), (12, 15, 20))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 30], fill=(30, 36, 46))
    d.text((12, 6), "defectlens — demo run (real output)", fill=(200, 210, 220),
           font=font(15))
    for i, line in enumerate(lines):
        colour = (251, 191, 36) if line.startswith("$") else (215, 224, 232)
        d.text((14, 38 + i * lh), line, fill=colour, font=font(16))
    return img
