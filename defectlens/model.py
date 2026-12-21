"""Reference (normal-only) anomaly model: per-patch-position diagonal
Mahalanobis / z-score scoring, calibrated threshold, defect localisation."""
from __future__ import annotations

import numpy as np

from .features import GRID, patch_features

# Per-feature std floors: stop near-constant features exploding z-scores.
STD_FLOOR = np.array([2.0, 1.0, 0.6, 1.5, 2.5, 2.5, 0.03, 0.03])


class ReferenceModel:
    """Fit on NORMAL tiles only. Per patch position keeps drilled-hole
    patches from being compared with plain-texture patches, which is what
    makes missing/extra-hole defects detectable."""

    def __init__(self, grid: int = GRID, top_k: int = 3):
        self.grid = grid
        self.top_k = top_k
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(self, normal_images) -> "ReferenceModel":
        feats = np.stack([patch_features(im, self.grid) for im in normal_images])
        self.mean_ = feats.mean(axis=0)
        self.std_ = np.maximum(feats.std(axis=0), STD_FLOOR)
        return self

    def _check_fitted(self):
        if self.mean_ is None:
            raise RuntimeError("model is not fitted")

    def patch_scores(self, image: np.ndarray) -> np.ndarray:
        """(grid, grid) top-3 RMS z-score per patch."""
        self._check_fitted()
        z = (patch_features(image, self.grid) - self.mean_) / self.std_
        # RMS of the 3 largest |z|: a stain may move only mean/p10/dark_frac;
        # averaging over all 8 features would dilute exactly that signal.
        top = np.sort(np.abs(z), axis=2)[:, :, -3:]
        return np.sqrt((top ** 2).mean(axis=2))

    def score(self, image: np.ndarray) -> float:
        """Tile anomaly score = mean of the top-k hottest patches. A defect
        usually lights 1-4 patches; averaging all 64 would dilute it."""
        s = np.sort(self.patch_scores(image).ravel())[::-1]
        return float(s[: self.top_k].mean())

    def predict(self, image: np.ndarray) -> dict:
        if self.threshold_ is None:
            raise RuntimeError("threshold not calibrated; call calibrate()")
        ps = self.patch_scores(image)
        s = float(np.sort(ps.ravel())[::-1][: self.top_k].mean())
        return {"score": s, "threshold": self.threshold_,
                "verdict": "DEFECT" if s >= self.threshold_ else "OK",
                "patch_scores": ps,
                "boxes": localize(ps, image.shape[0], image.shape[1])}


def calibrate(scores, labels) -> tuple[float, list[dict]]:
    """Pick threshold maximising F1 on the validation split; also return the
    full sweep table so the choice is auditable, not magic."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    candidates = np.unique(np.concatenate(
        [np.quantile(scores, np.linspace(0.02, 0.98, 49)), scores]))
    sweep, best_t, best_f1 = [], float(candidates[0]), -1.0
    for t in candidates:
        pred = (scores >= t).astype(int)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fp = int(((pred == 1) & (labels == 0)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        tn = int(((pred == 0) & (labels == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        youden = rec + (tn / (tn + fp) if tn + fp else 0.0) - 1
        sweep.append({"threshold": round(float(t), 3), "precision": round(prec, 4),
                      "recall": round(rec, 4), "f1": round(f1, 4),
                      "youden_j": round(youden, 4)})
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, sweep


def localize(patch_scores: np.ndarray, img_h: int, img_w: int,
             hot_z: float = 2.5) -> list[dict]:
    """Connected components (4-neighbour BFS) over hot patches -> pixel boxes,
    hottest first. Pure numpy/python, no cv2."""
    grid = patch_scores.shape[0]
    ph, pw = img_h // grid, img_w // grid
    hot = patch_scores >= hot_z
    seen = np.zeros_like(hot)
    boxes = []
    for i in range(grid):
        for j in range(grid):
            if not hot[i, j] or seen[i, j]:
                continue
            stack, cells = [(i, j)], []
            seen[i, j] = True
            while stack:
                a, b = stack.pop()
                cells.append((a, b))
                for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    na, nb = a + da, b + db
                    if (0 <= na < grid and 0 <= nb < grid and hot[na, nb]
                            and not seen[na, nb]):
                        seen[na, nb] = True
                        stack.append((na, nb))
            rows = [c[0] for c in cells]
            cols = [c[1] for c in cells]
            boxes.append({
                "x0": min(cols) * pw, "y0": min(rows) * ph,
                "x1": (max(cols) + 1) * pw, "y1": (max(rows) + 1) * ph,
                "patches": len(cells),
                "peak_score": round(float(max(patch_scores[a, b] for a, b in cells)), 2),
            })
    return sorted(boxes, key=lambda b: -b["peak_score"])
