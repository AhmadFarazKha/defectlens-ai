"""Evaluation metrics implemented from scratch (no sklearn)."""
from __future__ import annotations

import numpy as np


def roc_auc(scores, labels) -> float:
    """ROC AUC via the Mann-Whitney U statistic with tie correction."""
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("AUC needs both classes present")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order), float)
    sorted_scores = np.concatenate([pos, neg])[order]
    i = 0
    while i < len(sorted_scores):  # average ranks for ties
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rank_pos = ranks[: len(pos)].sum()
    return float((rank_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def roc_curve(scores, labels):
    scores = np.asarray(scores, float)
    labels = np.asarray(labels, int)
    thresholds = np.concatenate([[scores.max() + 1],
                                 np.sort(np.unique(scores))[::-1]])
    fpr, tpr = [], []
    P, N = (labels == 1).sum(), (labels == 0).sum()
    for t in thresholds:
        pred = scores >= t
        tpr.append(float((pred & (labels == 1)).sum() / P))
        fpr.append(float((pred & (labels == 0)).sum() / N))
    return fpr, tpr


def confusion(scores, labels, threshold) -> dict:
    pred = (np.asarray(scores) >= threshold).astype(int)
    labels = np.asarray(labels, int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4),
            "accuracy": round((tp + tn) / max(tp + fp + fn + tn, 1), 4)}


def per_type_recall(tiles, scores, threshold) -> dict:
    out = {}
    for t, s in zip(tiles, scores):
        if t.label == 1:
            hit, n = out.get(t.defect_type, (0, 0))
            out[t.defect_type] = (hit + int(s >= threshold), n + 1)
    return {k: {"detected": h, "total": n, "recall": round(h / n, 4)}
            for k, (h, n) in sorted(out.items())}


def localization_hit_rate(tiles, boxes_list) -> dict:
    """Fraction of defect tiles where a predicted box contains the ground
    truth mask centroid (coarse but honest localisation check)."""
    hits = total = 0
    for t, boxes in zip(tiles, boxes_list):
        if t.label == 0 or not t.mask.any():
            continue
        total += 1
        ys, xs = np.nonzero(t.mask)
        cx, cy = xs.mean(), ys.mean()
        if any(b["x0"] <= cx < b["x1"] and b["y0"] <= cy < b["y1"] for b in boxes):
            hits += 1
    return {"hits": hits, "total": total,
            "rate": round(hits / total, 4) if total else 0.0}
