import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from ora_lite import metrics, replay


class Benchmark(unittest.TestCase):
    def test_linear_interpolation(self):
        self.assertAlmostEqual(metrics.percentile([1, 11, 6], 0.95), 10.5)
        self.assertEqual(metrics.percentile([4], 1), 4)

    def test_invalid_samples(self):
        for bad in ([], [-1], [float("nan")], [float("inf")], [True]):
            with self.assertRaises(ValueError):
                metrics.percentile(bad, 0.5)

    def test_exact_thresholds(self):
        self.assertEqual(metrics.stats([14.99, 15])["below_15_mm"], 1)
        self.assertEqual(metrics.stats([167, 168], True)["within_167_ms"], 1)

    def test_independent_folds(self):
        d = metrics.reference()["eight_fold_mm"]
        self.assertEqual((d["all"]["n"], d["all"]["median"]), (3210, 35.286))
        self.assertEqual((d["blue"]["n"], d["blue"]["median"]), (1590, 32.0028))

    def test_missing_timing(self):
        data = json.loads(Path(metrics.__file__).with_name("measurements.json").read_bytes())
        data["modes"]["known"]["ms"].pop()
        with self.assertRaises(ValueError):
            metrics.summarize(data)

    def test_immutable_reference(self):
        d = metrics.reference()
        self.assertEqual(
            d["pooled_ms"],
            dict(n=643, median=25.601, p95=30.9803, maximum=31.9605, within_167_ms=643),
        )
        for split, median, count in [("known", 14.3844, 58), ("shared", 28.8093, 27)]:
            entry = d["modes"][split]
            self.assertEqual(entry["blue_mm"]["median"], median)
            self.assertEqual(entry["blue_mm"]["below_15_mm"], count)
            self.assertEqual(entry["grip_correct"], 215)
        self.assertEqual(d["modes"]["official"]["grip_correct"], 145)

    def test_archive_rejected_before_unpack(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "bad.tar.gz"
            f.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unrecognized archive"):
                replay.extract(f, replay.RUNTIME, Path(d) / "runtime")
            self.assertFalse((Path(d) / "runtime").exists())

    def test_release_files(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            json.loads((root / "docs/reference.json").read_text()), metrics.reference()
        )
        video = root / "assets/ora-lite.mp4"
        if video.exists():
            meta = json.loads((video.parent / "video.json").read_text())
            self.assertEqual(meta["frames"], 900)
            self.assertEqual(hashlib.sha256(video.read_bytes()).hexdigest(), meta["sha256"])


@unittest.skipUnless(
    importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"),
    "install the vision extra",
)
class Vision(unittest.TestCase):
    def test_cup_detection(self):
        from ora_lite.synthetic import generated
        from ora_lite.geometry import segment

        rgb, _, _ = next(generated())
        self.assertGreater(segment(rgb[0], True, False)[-1], 0.9)
        self.assertEqual(segment(rgb[0], False, False)[-1], 0)

    def test_rotation(self):
        import numpy as np
        from ora_lite.geometry import rot, six

        R = np.eye(3)
        np.testing.assert_allclose(rot(six(R)), R)

    def test_geometry(self):
        from ora_lite.synthetic import benchmark

        self.assertEqual(benchmark()["ms"]["n"], 120)
