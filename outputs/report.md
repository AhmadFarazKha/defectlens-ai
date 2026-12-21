# DefectLens AI — evaluation report

Data: **SYNTHETIC seeded brushed-metal tiles (not factory data)** (seed 20261221). Train 120
normal tiles; validation 80; test 120
(60 normal / 60 defect).

Threshold 2.863 chosen by max F1 on validation,
never on test.

| Metric (test) | Value |
|---|---|
| ROC AUC | 0.9897 |
| Precision | 1.0 |
| Recall | 0.9 |
| F1 | 0.9474 |
| Accuracy | 0.95 |
| TP/FP/FN/TN | 54/0/6/60 |
| Localisation centroid hit rate | 57/60 |
| Latency | 17.33 ms/image (CPU) |

## Per-defect-type recall (test)
| Type | Detected | Recall |
|---|---|---|
| crack | 9/10 | 90% |
| dent | 7/10 | 70% |
| extra_hole | 10/10 | 100% |
| missing_hole | 10/10 | 100% |
| scratch | 10/10 | 100% |
| stain | 8/10 | 80% |

## Failure cases (honest)
Missed defects: 6 — [{'defect_type': 'stain', 'severity': 0.45, 'score': 2.59}, {'defect_type': 'stain', 'severity': 0.45, 'score': 2.56}, {'defect_type': 'dent', 'severity': 0.45, 'score': 1.76}, {'defect_type': 'dent', 'severity': 0.45, 'score': 2.5}, {'defect_type': 'crack', 'severity': 0.45, 'score': 2.85}, {'defect_type': 'dent', 'severity': 1.0, 'score': 2.72}]
False alarms: 0 — []

## Validation threshold sweep (every 4th candidate)
| Threshold | Precision | Recall | F1 | Youden J |
|---|---|---|---|---|
| 1.156 | 0.5 | 1.0 | 0.6667 | 0.0 |
| 1.282 | 0.5195 | 1.0 | 0.6838 | 0.075 |
| 1.423 | 0.5333 | 1.0 | 0.6957 | 0.125 |
| 1.565 | 0.5556 | 1.0 | 0.7143 | 0.2 |
| 1.687 | 0.5714 | 1.0 | 0.7273 | 0.25 |
| 1.719 | 0.597 | 1.0 | 0.7477 | 0.325 |
| 1.792 | 0.6154 | 1.0 | 0.7619 | 0.375 |
| 1.823 | 0.6452 | 1.0 | 0.7843 | 0.45 |
| 1.901 | 0.6667 | 1.0 | 0.8 | 0.5 |
| 1.972 | 0.7018 | 1.0 | 0.8247 | 0.575 |
| 2.115 | 0.7273 | 1.0 | 0.8421 | 0.625 |
| 2.123 | 0.7547 | 1.0 | 0.8602 | 0.675 |
| 2.159 | 0.8 | 1.0 | 0.8889 | 0.75 |
| 2.233 | 0.8333 | 1.0 | 0.9091 | 0.8 |
| 2.408 | 0.8889 | 1.0 | 0.9412 | 0.875 |
| 2.562 | 0.907 | 0.975 | 0.9398 | 0.875 |
| 2.643 | 0.975 | 0.975 | 0.975 | 0.95 |
| 3.025 | 1.0 | 0.95 | 0.9744 | 0.95 |
| 3.365 | 1.0 | 0.875 | 0.9333 | 0.875 |
| 4.109 | 1.0 | 0.825 | 0.9041 | 0.825 |
| 4.885 | 1.0 | 0.775 | 0.8732 | 0.775 |
| 6.922 | 1.0 | 0.7 | 0.8235 | 0.7 |
| 7.196 | 1.0 | 0.65 | 0.7879 | 0.65 |
| 7.82 | 1.0 | 0.575 | 0.7302 | 0.575 |
| 8.143 | 1.0 | 0.525 | 0.6885 | 0.525 |
| 8.534 | 1.0 | 0.45 | 0.6207 | 0.45 |
| 8.848 | 1.0 | 0.4 | 0.5714 | 0.4 |
| 10.617 | 1.0 | 0.325 | 0.4906 | 0.325 |
| 10.737 | 1.0 | 0.275 | 0.4314 | 0.275 |
| 11.161 | 1.0 | 0.2 | 0.3333 | 0.2 |
| 15.97 | 1.0 | 0.15 | 0.2609 | 0.15 |
| 21.161 | 1.0 | 0.1 | 0.1818 | 0.1 |
| 27.15 | 1.0 | 0.025 | 0.0488 | 0.025 |
