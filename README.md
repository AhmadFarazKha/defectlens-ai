# DefectLens AI — Industrial Visual-Inspection Anomaly Detection

**Computer Vision flagship by Ahmad Faraz Khan** (Islamabad, Pakistan — open to
remote roles worldwide). A normal-only anomaly detector for manufactured
surface tiles: it learns what a good brushed-metal part looks like from
defect-free examples only, then flags and localises scratches, dents, stains,
cracks, and missing/extra drilled holes on new parts — with a calibrated
threshold, heatmap evidence, and measured ROC/F1 numbers, not demo magic.

> **Honest data note:** the bundled dataset is **synthetic** — seeded
> brushed-metal tiles generated in code (`defectlens/dataset.py`) with
> ground-truth masks. It proves the pipeline end-to-end on real pixels; it is
> not factory data and the numbers below must be re-measured on real line
> images before any production claim.

![CLI output](outputs/cli_output.png)

## Problem
Factories rarely have labelled defect photos for every failure mode, but they
have thousands of good parts. Supervised classifiers starve; what quality
teams need first is a trustworthy "this part looks wrong, and here is where"
signal with a threshold they can defend. Most portfolio CV projects stop at
a YOLO bounding-box demo on a public dataset — no calibration, no per-defect
recall, no failure analysis. DefectLens is built around exactly those gaps.

## Features
- **Patch-grid features on real pixels** (8x8 grid; per patch: mean, std,
  gradient energy, Laplacian edge density, p10/p90, dark/bright pixel
  fraction) with per-tile illumination centring so lighting drift neither
  fakes nor hides defects.
- **Per-patch-position reference model** fit on normal tiles only (diagonal
  Mahalanobis z-scores). Position awareness is what makes a *missing* drilled
  hole detectable — a global texture model cannot see an absent feature.
- **Calibrated threshold**: chosen by maximum F1 on a validation split, with
  the full threshold sweep (precision/recall/F1/Youden J) published in
  `outputs/report.md`. The test set never touches the threshold.
- **Localisation**: hot patches -> connected components -> pixel boxes, drawn
  on a heatmap overlay per defect type.
- **Measured evaluation**: ROC AUC (Mann-Whitney, implemented from scratch),
  precision/recall/F1, per-defect-type recall, localisation hit rate,
  latency, and an explicit missed-defect list.
- **Zero heavy dependencies**: Python 3.10+, numpy + Pillow only. No OpenCV,
  no GPU, no model download. ~17 ms/image on CPU.
- **Predict your own PNG**: `python -m defectlens predict tile.png`.

## Architecture
```mermaid
flowchart LR
    A[Normal tiles only] --> B[Patch features 8x8]
    B --> C[Per-position reference<br/>mean / std]
    D[New tile] --> E[Patch features]
    E --> F[Top-3 RMS z-score<br/>per patch]
    C --> F
    F --> G[Tile score<br/>mean of 3 hottest patches]
    G --> H{score >= 2.86?}
    H -->|yes| I[DEFECT + heatmap + boxes]
    H -->|no| J[OK]
    K[Validation split] --> L[F1 threshold calibration] --> H
```

## Screenshots (real run output)
| Scratch heatmap | Missing-hole heatmap | ROC curve |
|---|---|---|
| ![scratch](outputs/heatmap_scratch.png) | ![missing hole](outputs/heatmap_missing_hole.png) | ![roc](outputs/roc_chart.png) |

![Score distribution](outputs/score_distribution.png)

## Measured results (synthetic test set, seed 20261221)
Dataset: 120 normal train tiles, 80
validation, 120 test (60 normal /
60 defect, 10 per defect type, ~30% subtle severity).
Threshold 2.863 from validation F1.

| Metric | Value |
|---|---|
| ROC AUC | 0.9897 |
| Precision | 1.0 |
| Recall | 0.9 |
| F1 | 0.9474 |
| Accuracy | 0.95 |
| TP / FP / FN / TN | 54 / 0 / 6 / 60 |
| Localisation centroid hit rate | 57/60 (95%) |
| Latency | 17.33 ms/image (CPU, numpy) |

Per-defect-type recall:

| Type | Detected | Recall |
|---|---|---|
| crack | 9/10 | 90% |
| dent | 7/10 | 70% |
| extra_hole | 10/10 | 100% |
| missing_hole | 10/10 | 100% |
| scratch | 10/10 | 100% |
| stain | 8/10 | 80% |

**Failure cases, honestly:** 6 defects missed,
0 false alarms. Five of the six misses are
subtle-severity (0.45x contrast) stain/dent/crack cases scoring just under
the threshold — soft, low-contrast blobs are this classical feature set's
known weak spot, and the report lists every miss with its score.

## Setup
Windows PowerShell:
```powershell
git clone https://github.com/AhmadFarazKha/defectlens-ai
cd defectlens-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\run_demo.py
python -m unittest discover -s tests
```
Linux / macOS:
```bash
git clone https://github.com/AhmadFarazKha/defectlens-ai
cd defectlens-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_demo.py
python -m unittest discover -s tests
```

## Usage
```bash
python scripts/run_demo.py                 # dataset -> fit -> evaluate -> outputs/
python -m defectlens demo                  # same, via package CLI
python -m defectlens predict my_tile.png   # score one PNG (JSON verdict + boxes)
```

## Limitations
- Synthetic data only; real surfaces (reflections, oil, vibration blur,
  part misalignment) will shift every number. Refit + recalibrate on real
  normal parts from the actual line first.
- Assumes roughly registered parts (holes at known positions) and controlled
  lighting — standard for inspection cells, wrong for handheld photos.
- Classical features, not a learned model: subtle stains/dents are the weak
  spot (see misses). A PatchCore/Anomalib-style embedding model is the
  upgrade path once real data exists; this repo is the explainable baseline
  and evaluation harness it should have to beat.
- Not a replacement for a trained, validated inspection system on a real
  production line.

## Roadmap
- Real-image import + per-line recalibration workflow
- PatchCore-style embedding backend behind the same eval harness
- Misalignment tolerance via patch-position jitter augmentation
- ONNX/edge export notes for line-side deployment

## Credits & license
Built by **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer — Islamabad,
Pakistan; open to AI / Computer Vision / ML roles, remote worldwide and in
Islamabad/Rawalpindi. Method references: MVTec AD anomaly-detection
benchmark conventions and Intel Anomalib's normal-only inspection framing
(see `RESEARCH.md`); all code and data generation here are original.
MIT License — see `LICENSE`. Dependencies: numpy (BSD), Pillow (HPND).
