"""Real tests: features, scoring, threshold, AUC, localisation, CLI/report."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defectlens.cli import predict_image, run_demo
from defectlens.dataset import DEFECT_TYPES, generate_dataset, make_tile
from defectlens.features import FEATURE_NAMES, patch_features, to_gray
from defectlens.metrics import (confusion, localization_hit_rate,
                                per_type_recall, roc_auc, roc_curve)
from defectlens.model import ReferenceModel, calibrate, localize


class TestDataset(unittest.TestCase):
    def test_deterministic_seed(self):
        a, _, _ = generate_dataset(seed=7, n_train_normal=3, n_val_each=2,
                                   n_test_each=2)
        b, _, _ = generate_dataset(seed=7, n_train_normal=3, n_val_each=2,
                                   n_test_each=2)
        self.assertTrue(np.array_equal(a[0].image, b[0].image))

    def test_split_sizes_and_balance(self):
        train, val, test = generate_dataset()
        self.assertEqual((len(train), len(val), len(test)), (120, 80, 120))
        self.assertTrue(all(t.label == 0 for t in train))
        self.assertEqual(sum(t.label for t in test), 60)

    def test_all_defect_types_present_in_test(self):
        _, _, test = generate_dataset()
        self.assertEqual({t.defect_type for t in test if t.label == 1},
                         set(DEFECT_TYPES))

    def test_defect_masks_nonempty_normal_empty(self):
        rng = np.random.default_rng(1)
        self.assertFalse(make_tile(rng).mask.any())
        for dt in DEFECT_TYPES:
            self.assertTrue(make_tile(rng, dt).mask.any(), dt)

    def test_unknown_defect_raises(self):
        with self.assertRaises(ValueError):
            make_tile(np.random.default_rng(0), "explosion")

    def test_image_shape_dtype(self):
        t = make_tile(np.random.default_rng(0), "scratch")
        self.assertEqual(t.image.shape, (128, 128, 3))
        self.assertEqual(t.image.dtype, np.uint8)


class TestFeatures(unittest.TestCase):
    def test_shape(self):
        f = patch_features(np.full((128, 128, 3), 150, np.uint8))
        self.assertEqual(f.shape, (8, 8, len(FEATURE_NAMES)))

    def test_flat_image_zero_std_grad(self):
        f = patch_features(np.full((128, 128, 3), 150, np.uint8))
        self.assertTrue(np.allclose(f[..., 1], 0))   # std
        self.assertTrue(np.allclose(f[..., 2], 0))   # gradient energy

    def test_dark_patch_dark_frac(self):
        img = np.full((128, 128, 3), 180, np.uint8)
        img[:16, :16] = 40
        f = patch_features(img)
        self.assertGreater(f[0, 0, FEATURE_NAMES.index("dark_frac")], 0.9)
        self.assertEqual(f[4, 4, FEATURE_NAMES.index("dark_frac")], 0.0)

    def test_illumination_centring(self):
        rng = np.random.default_rng(3)
        img = np.clip(120 + rng.normal(0, 5, (128, 128, 3)), 0, 255).astype(np.uint8)
        bright = np.clip(img.astype(int) + 40, 0, 255).astype(np.uint8)
        self.assertAlmostEqual(patch_features(img)[..., 0].mean(),
                               patch_features(bright)[..., 0].mean(), delta=1.0)

    def test_indivisible_grid_raises(self):
        with self.assertRaises(ValueError):
            patch_features(np.zeros((100, 100, 3), np.uint8))

    def test_to_gray_luma(self):
        g = to_gray(np.array([[[255, 0, 0]]], np.uint8))
        self.assertAlmostEqual(float(g[0, 0]), 0.299 * 255, places=3)

    def test_to_gray_2d_passthrough(self):
        self.assertEqual(to_gray(np.zeros((4, 4))).shape, (4, 4))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.test = generate_dataset()
        cls.model = ReferenceModel().fit([t.image for t in cls.train])
        thr, _ = calibrate([cls.model.score(t.image) for t in cls.val],
                           [t.label for t in cls.val])
        cls.model.threshold_ = thr

    def test_unfitted_raises(self):
        with self.assertRaises(RuntimeError):
            ReferenceModel().score(self.test[0].image)

    def test_uncalibrated_predict_raises(self):
        m = ReferenceModel().fit([t.image for t in self.train[:5]])
        with self.assertRaises(RuntimeError):
            m.predict(self.test[0].image)

    def test_defect_scores_above_normal_median(self):
        ns = np.median([self.model.score(t.image) for t in self.test
                        if t.label == 0])
        ds = np.median([self.model.score(t.image) for t in self.test
                        if t.label == 1])
        self.assertGreater(ds, ns + 1.0)

    def test_missing_hole_detected(self):
        rng = np.random.default_rng(11)
        hits = sum(self.model.predict(make_tile(rng, "missing_hole").image)
                   ["verdict"] == "DEFECT" for _ in range(10))
        self.assertGreaterEqual(hits, 9)

    def test_extra_hole_detected(self):
        rng = np.random.default_rng(12)
        hits = sum(self.model.predict(make_tile(rng, "extra_hole").image)
                   ["verdict"] == "DEFECT" for _ in range(10))
        self.assertGreaterEqual(hits, 9)

    def test_normal_false_alarm_rate_low(self):
        rng = np.random.default_rng(13)
        alarms = sum(self.model.predict(make_tile(rng).image)["verdict"]
                     == "DEFECT" for _ in range(40))
        self.assertLessEqual(alarms, 2)

    def test_predict_shape(self):
        r = self.model.predict(self.test[0].image)
        self.assertEqual(r["patch_scores"].shape, (8, 8))
        self.assertIn(r["verdict"], ("OK", "DEFECT"))
        self.assertIsInstance(r["boxes"], list)

    def test_patch_scores_nonnegative(self):
        self.assertTrue((self.model.patch_scores(self.test[0].image) >= 0).all())


class TestCalibrateAndMetrics(unittest.TestCase):
    def test_calibrate_perfect_separation(self):
        thr, sweep = calibrate([0.1, 0.2, 5.0, 6.0], [0, 0, 1, 1])
        self.assertTrue(0.2 < thr <= 5.0)
        self.assertTrue(sweep)

    def test_calibrate_sweep_fields(self):
        _, sweep = calibrate([0.1, 5.0], [0, 1])
        for k in ("threshold", "precision", "recall", "f1", "youden_j"):
            self.assertIn(k, sweep[0])

    def test_auc_perfect(self):
        self.assertEqual(roc_auc([0.1, 0.2, 5, 6], [0, 0, 1, 1]), 1.0)

    def test_auc_chance_and_reversed(self):
        self.assertAlmostEqual(roc_auc([1, 1, 1, 1], [0, 0, 1, 1]), 0.5)
        self.assertEqual(roc_auc([5, 6, 0.1, 0.2], [0, 0, 1, 1]), 0.0)

    def test_auc_single_class_raises(self):
        with self.assertRaises(ValueError):
            roc_auc([1, 2], [1, 1])

    def test_roc_curve_endpoints(self):
        fpr, tpr = roc_curve([0.1, 5.0], [0, 1])
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))

    def test_confusion_counts(self):
        c = confusion([0.1, 5, 6, 0.2], [0, 1, 0, 1], 1.0)
        self.assertEqual((c["tp"], c["fp"], c["fn"], c["tn"]), (1, 1, 1, 1))
        self.assertEqual(c["f1"], 0.5)

    def test_per_type_recall(self):
        _, _, test = generate_dataset(n_train_normal=2, n_val_each=2,
                                      n_test_each=12)
        out = per_type_recall(test, [10.0] * len(test), 1.0)
        self.assertTrue(all(v["recall"] == 1.0 for v in out.values()))

    def test_localization_hit_rate(self):
        rng = np.random.default_rng(5)
        t = make_tile(rng, "extra_hole")
        ys, xs = np.nonzero(t.mask)
        box = [{"x0": int(xs.min()) - 5, "y0": int(ys.min()) - 5,
                "x1": int(xs.max()) + 5, "y1": int(ys.max()) + 5}]
        self.assertEqual(localization_hit_rate([t], [box])["rate"], 1.0)
        self.assertEqual(localization_hit_rate([t], [[]])["rate"], 0.0)


class TestLocalize(unittest.TestCase):
    def test_no_hot_patches_no_boxes(self):
        self.assertEqual(localize(np.zeros((8, 8)), 128, 128), [])

    def test_single_hot_patch_box(self):
        ps = np.zeros((8, 8)); ps[2, 3] = 9.0
        boxes = localize(ps, 128, 128)
        self.assertEqual(len(boxes), 1)
        self.assertEqual((boxes[0]["x0"], boxes[0]["y0"],
                          boxes[0]["x1"], boxes[0]["y1"]), (48, 32, 64, 48))

    def test_adjacent_merge_diagonal_separate(self):
        ps = np.zeros((8, 8)); ps[0, 0] = ps[0, 1] = 9.0; ps[5, 5] = 8.0
        boxes = localize(ps, 128, 128)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]["patches"], 2)  # hottest first


class TestEndToEnd(unittest.TestCase):
    def test_demo_report_shape_and_quality(self):
        with tempfile.TemporaryDirectory() as td:
            r = run_demo(Path(td))
            self.assertGreaterEqual(r["test_metrics"]["roc_auc"], 0.95)
            self.assertGreaterEqual(r["test_metrics"]["f1"], 0.85)
            for name in ("report.json", "report.md", "roc_chart.png",
                         "score_distribution.png", "cli_output.png",
                         "heatmap_scratch.png", "heatmap_normal.png"):
                self.assertTrue((Path(td) / name).exists(), name)
            saved = json.loads((Path(td) / "report.json").read_text())
            self.assertIn("SYNTHETIC", saved["data"])

    def test_predict_user_png(self):
        rng = np.random.default_rng(21)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tile.png"
            Image.fromarray(make_tile(rng, "extra_hole").image).save(p)
            out = predict_image(str(p))
            self.assertEqual(out["verdict"], "DEFECT")
            self.assertIn("SYNTHETIC", out["note"])


if __name__ == "__main__":
    unittest.main()
