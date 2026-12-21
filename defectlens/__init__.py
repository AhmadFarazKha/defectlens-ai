"""DefectLens AI — industrial visual-inspection anomaly detection.

Patch-grid features + per-position normal-only reference model (diagonal
Mahalanobis z-scores), calibrated threshold, heatmap + box localisation.
Synthetic seeded data; see README limitations.
"""
from .dataset import DEFECT_TYPES, Tile, generate_dataset, make_tile
from .features import FEATURE_NAMES, patch_features
from .metrics import confusion, roc_auc
from .model import ReferenceModel, calibrate, localize

__version__ = "1.0.0"
__all__ = ["DEFECT_TYPES", "Tile", "generate_dataset", "make_tile",
           "FEATURE_NAMES", "patch_features", "confusion", "roc_auc",
           "ReferenceModel", "calibrate", "localize"]
