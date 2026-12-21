# DefectLens AI — research & uniqueness note

Protocol: `RESEARCH-UNIQUENESS-PROTOCOL.md` (evidence first, no
"nobody can build this" claims).

## Demand
Industrial visual inspection / surface-defect detection is a standing
Computer Vision hiring niche (manufacturing QC, automotive, electronics,
steel/textile surface inspection), and normal-only anomaly detection is the
practical entry point because labelled defects are scarce. The scarce,
hireable combination shown here is not "ran a detector" but calibration,
per-defect-type recall, localisation evidence, and failure analysis — the
parts production QC actually audits.

## Competitors / prior art
| Tool / benchmark | What it does well | Where it stops for this use |
|---|---|---|
| Intel Anomalib (PatchCore, PaDiM, etc.) | State-of-the-art normal-only anomaly detection, MVTec AD results | Heavy PyTorch stack; needs real dataset + GPU-friendly setup; threshold/localisation reporting still on you |
| MVTec AD benchmark | Standard real defect dataset + protocol | Data/benchmark, not a deployable detector; licence restricts commercial use |
| Commercial QC suites (e.g. Cognex, Keyence vision) | Line-proven hardware+software, support | Closed, licence/hardware cost, not inspectable or portable |
| Typical portfolio YOLO defect demo | Quick bounding boxes | Needs labelled defects; no calibration, no per-type recall, no failure list |
| **DefectLens AI** | Zero-heavy-dependency, explainable per-position reference model; calibrated threshold + sweep; per-type recall; heatmap/box localisation; seeded synthetic harness with ground truth; 35 tests | Synthetic data only; classical features weaker than learned embeddings on subtle texture defects |

Gap statement: no small, dependency-light, fully measured normal-only
inspection baseline was found that ships calibration + per-type recall +
localisation + failure analysis together; Anomalib is stronger as a model
but is a framework, not this auditable baseline+harness.

## Scorecard (/100)
| Criterion | Score | Justification |
|---|---|---|
| Demand evidence /25 | 21 | Standing industrial-QC CV niche; normal-only framing matches real label scarcity |
| Gap vs existing tools /25 | 19 | Named competitors above; gap is the measured, explainable, dependency-light package, not a new algorithm |
| Real integration depth /20 | 16 | Real pixel pipeline, CLI predict on user PNG, heatmaps/boxes; no camera/PLC integration |
| Measured proof /20 | 18 | AUC 0.9897, F1 0.9474, per-type recall, localisation 57/60, latency, published misses; synthetic data caps this |
| Ahmad-edge fit /10 | 9 | CV + full-stack + eval discipline intersection |
| **Total** | **83** | Ships (>=70); honestly below the 85 flagship bar because data is synthetic — real line images + a learned-embedding comparison are what would earn the remaining points |

## Reviewer attacks, answered
- "Synthetic data, so numbers are meaningless." -> Labelled synthetic
  everywhere; the harness (splits, calibration, per-type recall, misses) is
  the deliverable and transfers unchanged to real tiles. Numbers are never
  presented as factory performance.
- "Threshold tuned on test?" -> No: max-F1 on validation, sweep published in
  `outputs/report.md`; test touched once.
- "Just use PatchCore." -> Agreed as upgrade path (README roadmap); this is
  the explainable CPU baseline it must beat, at ~17 ms/image with no GPU.
- "Missing hole is trivial / impossible?" -> Per-patch-position reference
  makes absence detectable: missing_hole recall 10/10,
  extra_hole 10/10 on test.
- "Where does it fail?" -> 6 misses listed with scores in
  `outputs/report.json`; 5 of 6 are subtle-severity soft defects
  (stain 8/10, dent 7/10).
- "Lighting changes break it." -> Per-tile illumination centring + a unit
  test (`test_illumination_centring`); registered-part assumption stated.
