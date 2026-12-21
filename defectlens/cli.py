"""CLI: `python -m defectlens demo` (full eval) and
`python -m defectlens predict path/to/tile.png` (single user image)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import DEFECT_TYPES, generate_dataset
from .metrics import (confusion, localization_hit_rate, per_type_recall,
                      roc_auc, roc_curve)
from .model import ReferenceModel, calibrate, localize
from .visualize import cli_capture, heatmap_overlay, roc_chart, score_chart

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"


def run_demo(out_dir: Path = OUTPUTS, seed: int = 20261221) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = generate_dataset(seed=seed)
    model = ReferenceModel().fit([t.image for t in train])

    val_scores = [model.score(t.image) for t in val]
    threshold, sweep = calibrate(val_scores, [t.label for t in val])
    model.threshold_ = threshold

    t0 = time.perf_counter()
    test_scores, boxes_list = [], []
    for t in test:
        ps = model.patch_scores(t.image)
        test_scores.append(float(np.sort(ps.ravel())[::-1][: model.top_k].mean()))
        boxes_list.append(localize(ps, t.image.shape[0], t.image.shape[1]))
    latency_ms = (time.perf_counter() - t0) / len(test) * 1000

    labels = [t.label for t in test]
    auc = roc_auc(test_scores, labels)
    conf = confusion(test_scores, labels, threshold)
    per_type = per_type_recall(test, test_scores, threshold)
    loc = localization_hit_rate(test, boxes_list)

    failures = [{"defect_type": t.defect_type, "severity": t.severity,
                 "score": round(s, 2)}
                for t, s in zip(test, test_scores)
                if t.label == 1 and s < threshold]
    false_alarms = [{"score": round(s, 2)} for t, s in zip(test, test_scores)
                    if t.label == 0 and s >= threshold]

    report = {
        "project": "DefectLens AI",
        "data": "SYNTHETIC seeded brushed-metal tiles (not factory data)",
        "seed": seed,
        "dataset": {"train_normal": len(train), "val": len(val),
                    "test": len(test),
                    "test_normal": sum(1 for t in test if t.label == 0),
                    "test_defect": sum(1 for t in test if t.label == 1),
                    "defect_types": DEFECT_TYPES},
        "threshold_from_validation_f1": round(threshold, 3),
        "test_metrics": {"roc_auc": round(auc, 4), **conf},
        "per_defect_type_recall": per_type,
        "localization_centroid_hit_rate": loc,
        "latency_ms_per_image": round(latency_ms, 2),
        "missed_defects": failures,
        "false_alarms": false_alarms,
        "threshold_sweep_validation": sweep[::4],
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    # Charts + one heatmap example per defect type and one normal tile.
    fpr, tpr = roc_curve(test_scores, labels)
    roc_chart(fpr, tpr, auc).save(out_dir / "roc_chart.png")
    ns = [s for t, s in zip(test, test_scores) if t.label == 0]
    ds = [s for t, s in zip(test, test_scores) if t.label == 1]
    score_chart(ns, ds, threshold).save(out_dir / "score_distribution.png")
    shown = set()
    for t, s, boxes in zip(test, test_scores, boxes_list):
        key = t.defect_type
        if key in shown or (t.label == 1 and s < threshold):
            continue
        shown.add(key)
        verdict = "DEFECT" if s >= threshold else "OK"
        heatmap_overlay(t.image, model.patch_scores(t.image), boxes,
                        f"{key}  score {s:.2f}  -> {verdict}").save(
            out_dir / f"heatmap_{key}.png")
        Image.fromarray(t.image).resize((384, 384), Image.NEAREST).save(
            out_dir / f"tile_{key}.png")

    lines = [
        "$ python scripts/run_demo.py",
        f"dataset (SYNTHETIC): train {len(train)} normal | val {len(val)} | test {len(test)}",
        f"threshold (validation F1): {threshold:.2f}",
        f"TEST  ROC AUC {auc:.3f}   precision {conf['precision']:.3f}   "
        f"recall {conf['recall']:.3f}   F1 {conf['f1']:.3f}",
        "per-type recall: " + "  ".join(
            f"{k} {v['detected']}/{v['total']}" for k, v in per_type.items()),
        f"localisation centroid hits: {loc['hits']}/{loc['total']} ({loc['rate']:.0%})",
        f"latency: {latency_ms:.1f} ms/image (CPU, numpy)",
        f"missed defects: {len(failures)}   false alarms: {len(false_alarms)}",
        "honest limit: synthetic tiles only - retrain on real line images",
    ]
    cli_capture(lines).save(out_dir / "cli_output.png")
    _write_report_md(out_dir, report)
    for line in lines:
        print(line)
    return report


def _write_report_md(out_dir: Path, r: dict) -> None:
    m = r["test_metrics"]
    rows = "\n".join(f"| {k} | {v['detected']}/{v['total']} | {v['recall']:.0%} |"
                     for k, v in r["per_defect_type_recall"].items())
    sweep = "\n".join(f"| {s['threshold']} | {s['precision']} | {s['recall']} "
                      f"| {s['f1']} | {s['youden_j']} |"
                      for s in r["threshold_sweep_validation"])
    (out_dir / "report.md").write_text(f"""# DefectLens AI — evaluation report

Data: **{r['data']}** (seed {r['seed']}). Train {r['dataset']['train_normal']}
normal tiles; validation {r['dataset']['val']}; test {r['dataset']['test']}
({r['dataset']['test_normal']} normal / {r['dataset']['test_defect']} defect).

Threshold {r['threshold_from_validation_f1']} chosen by max F1 on validation,
never on test.

| Metric (test) | Value |
|---|---|
| ROC AUC | {m['roc_auc']} |
| Precision | {m['precision']} |
| Recall | {m['recall']} |
| F1 | {m['f1']} |
| Accuracy | {m['accuracy']} |
| TP/FP/FN/TN | {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']} |
| Localisation centroid hit rate | {r['localization_centroid_hit_rate']['hits']}/{r['localization_centroid_hit_rate']['total']} |
| Latency | {r['latency_ms_per_image']} ms/image (CPU) |

## Per-defect-type recall (test)
| Type | Detected | Recall |
|---|---|---|
{rows}

## Failure cases (honest)
Missed defects: {len(r['missed_defects'])} — {r['missed_defects']}
False alarms: {len(r['false_alarms'])} — {r['false_alarms']}

## Validation threshold sweep (every 4th candidate)
| Threshold | Precision | Recall | F1 | Youden J |
|---|---|---|---|---|
{sweep}
""")


def predict_image(path: str, seed: int = 20261221) -> dict:
    """Score one user PNG against a reference model fit on the synthetic
    normal tiles. Resized to 128x128; verdict is only meaningful for
    similar brushed-metal tiles — stated in the output."""
    train, val, _ = generate_dataset(seed=seed)
    model = ReferenceModel().fit([t.image for t in train])
    threshold, _ = calibrate([model.score(t.image) for t in val],
                             [t.label for t in val])
    model.threshold_ = threshold
    # NEAREST resampling preserves pixel texture statistics; smoothing
    # filters would shift gradient/std features in every patch.
    img = Image.open(path).convert("RGB").resize((128, 128), Image.NEAREST)
    result = model.predict(np.asarray(img))
    return {"file": path, "score": round(result["score"], 3),
            "threshold": round(threshold, 3), "verdict": result["verdict"],
            "boxes": result["boxes"],
            "note": "reference fit on SYNTHETIC normal tiles; "
                    "recalibrate on real line images before production use"}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="defectlens")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    pp = sub.add_parser("predict")
    pp.add_argument("image")
    args = p.parse_args(argv)
    if args.cmd == "demo":
        run_demo()
    else:
        print(json.dumps(predict_image(args.image), indent=2))
    return 0
