"""Contracts for paired signal perturbations. No experimental data required."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stress import dead_axis, perturb, scenarios, scores, two_views


class StressTests(unittest.TestCase):
    def setUp(self):
        self.cases = {a[0]: a for a in scenarios()}
        self.w = np.random.default_rng(41).normal(size=(5, 150, 6))
        self.w[:, :, 0] += 1.0

    def test_plan_and_detector(self):
        self.assertEqual(len(self.cases), 27)
        for name, spec in self.cases.items():
            w = self.w.copy()
            x = perturb(w, spec)
            np.testing.assert_array_equal(w, self.w)
            np.testing.assert_array_equal(x, perturb(w, spec))
            self.assertEqual(x.shape, w.shape)
            expected = spec[-1] + 1 if name.startswith("dead_") else 0
            np.testing.assert_array_equal(dead_axis(x), np.full(len(x), expected))
        self.w[:, :, 1:3] = 0
        self.assertTrue((dead_axis(self.w) == -1).all())
        self.w[:, 1, 1] = np.nextafter(0, 1)
        self.assertTrue((dead_axis(self.w) == 3).all())

    def test_same_rigid_map(self):
        y = self.w
        for axis in "XYZ":
            r1 = perturb(y, self.cases[f"rot_{axis}+30"])
            r2 = perturb(r1, self.cases[f"rot_{axis}-30"])
            np.testing.assert_allclose(y, r2, atol=1e-12)

            def inner(z):
                return np.sum(z[:, :, :3] * z[:, :, 3:], axis=2)

            np.testing.assert_allclose(inner(r1), inner(y), atol=1e-12)

    def test_joint_clock_and_matched_noise(self):
        t = np.arange(150)[None, :, None] * np.ones((5, 150, 6))
        for ms in (2, 8):
            u = perturb(t, self.cases[f"jitter{ms}_2801"])
            self.assertTrue((np.diff(u, axis=1) > 0).all())
            np.testing.assert_array_equal(u[:, [0, -1]], t[:, [0, -1]])
            self.assertLessEqual(np.max(np.abs(u - t)), ms / 20)
            self.assertTrue((u[:, :, 0:1] == u).all())
        a = perturb(self.w, self.cases["noise2_1801"]) - self.w
        b = perturb(self.w, self.cases["noise10_1801"]) - self.w
        np.testing.assert_allclose(5 * a, b, atol=1e-14)

    def test_missing_samples_are_never_used(self):
        for level in (5, 25):
            cases = [self.cases[f"{m}{level}"] for m in ("linear", "hold")]
            masks = []
            for case in cases:
                y = perturb(self.w, case)
                missing = (y != self.w).all(2)
                masks.append(missing)
                self.assertTrue((missing.sum(axis=1) == level).all())
                z = self.w.copy()
                z[missing] = np.nan
                np.testing.assert_array_equal(y, perturb(z, case))
                _, j = np.where(missing)
                self.assertTrue((j > 0).all() and (j < 149).all())
            np.testing.assert_array_equal(*masks)
            line = np.arange(150)[None, :, None] * np.ones((5, 150, 6))
            np.testing.assert_allclose(perturb(line, cases[0]), line)

    def test_production_equivalence(self):
        from features import extract
        from serve7 import vector

        for kind in ("clean", "dead_gZ", "linear25"):
            w = perturb(self.w, self.cases[kind])
            x, z = two_views(w)
            np.testing.assert_array_equal(x, extract(w)[0])
            np.testing.assert_array_equal(z, vector(w))

    def test_error_partition_and_macro(self):
        from sklearn.metrics import f1_score

        y = np.array([1, 2, 3, 4, 5, 6, 4, 4, 4, 1])
        h = np.array([2, 2, 5, 5, 4, 4, 4, 4, 4, 1])
        result = scores(y, h)
        self.assertEqual((result["sitstand"], result["dynamic"], result["other"]), (2, 1, 2))
        self.assertAlmostEqual(result["macro_f1"], f1_score(y, h, average="macro"))
        self.assertAlmostEqual(result["acc"], 0.5)


if __name__ == "__main__":
    unittest.main()
