import unittest
import numpy as np
from numpy.testing import assert_allclose
from sklearn.metrics import f1_score
from scipy.spatial.transform import Rotation
from stress_inputs import rotate, change, scenarios
from measures import risk_curve, calibration, select, f1
from layers import temp, cut, limits, majority, signals, COMBOS, design
from features import extract
from prepare import intervals


class Tests(unittest.TestCase):
    def test_tied_risk(self):
        r = risk_curve(np.array([1, 0, 1, 0]), np.array([0, 0, 1, 2]))
        assert_allclose(r, [0.5, 0.5, 2 / 3, 0.5])
        assert_allclose(risk_curve(np.array([1, 0, 0]), np.zeros(3)), [1 / 3] * 3)

    def test_coverage(self):
        s = select(np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([1, 1, 0], bool))
        assert_allclose(
            [s["coverage"], s["capture"], s["risk"], s["missed"]], [2 / 3, 0.5, 0.5, 1 / 3]
        )
        self.assertEqual(cut(np.array([0, 1, 1, 0]), 0.75), 1)
        assert_allclose(limits(np.arange(5), np.arange(5), "ByClass", 0.8), [0, 1, 2, 3, 4, 3])

    def test_temperatures(self):
        x = np.random.default_rng(74).dirichlet(np.ones(6), 100)
        assert_allclose(temp(x, 1), x)
        for t in [0.1, 0.5, 1.1, 8]:
            assert_allclose(temp(x, t).argmax(1), x.argmax(1))
            assert_allclose(temp(x, t).sum(1), 1)

    def test_perfect(self):
        d = calibration(np.arange(6), np.eye(6))
        assert_allclose([d["nll"], d["brier"], d["ece10"]], [0] * 3)

    def test_majority(self):
        h = np.array([[5, 1, 1, 2, 2], [3, 2, 2, 2, 0]])
        assert_allclose(majority(h), [5, 2])
        self.assertEqual(len(set(COMBOS)), 31)

    def test_signals(self):
        p = np.full((4, 5, 6), 1 / 6)
        h = np.zeros((4, 5), int)
        s = signals(p, h)
        assert_allclose(s["JS"], 0, atol=1e-15)
        assert_allclose(s["Gap"], 1)
        assert_allclose(s["Vote"], 0)
        self.assertEqual(design(p, h).shape, (4, 22))

    def test_macro(self):
        y = np.arange(148) % 6
        h = np.random.default_rng(42).integers(0, 6, len(y))
        self.assertAlmostEqual(f1(y, h), f1_score(y, h, average="macro"))

    def test_windows(self):
        self.assertEqual(list(intervals(10, 159)), [])
        self.assertEqual(list(intervals(10, 160)), [10])
        self.assertEqual(list(intervals(10, 235)), [10, 85])
        w = np.random.default_rng(0).normal(size=(5, 150, 6))
        x, n = extract(w)
        self.assertEqual(x.shape, (5, 561))
        self.assertEqual(len(set(n)), 561)
        assert_allclose(x[[1]], extract(w[[1]])[0], atol=1e-10)
        with self.assertRaises(ValueError):
            extract(w[:, :128])
        w[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            extract(w)

    def test_rotation(self):
        w = np.random.default_rng(0).normal(size=(5, 150, 6))
        R = Rotation.from_euler("Z", 90, degrees=True).as_matrix()
        z = rotate(w, R)
        assert_allclose(z[:, :, 1], w[:, :, 0], atol=1e-12)
        assert_allclose(z[:, :, 4], w[:, :, 3], atol=1e-12)
        assert_allclose(rotate(z, R.T), w, atol=1e-12)
        assert_allclose(
            np.linalg.norm(z.reshape(-1, 3), axis=1), np.linalg.norm(w.reshape(-1, 3), axis=1)
        )

    def test_perturb(self):
        w = np.random.default_rng(19).normal(size=(5, 150, 6))
        self.assertEqual(len(list(scenarios())), 37)
        for i in list(scenarios())[1:]:
            assert_allclose(change(w, i), change(w, i))
        a, b, c = [change(w, ("x", "aug", 0, s, 0)) for s in ["rotation", "noise", "joint"]]
        assert_allclose(c, a + b - w, atol=1e-14)


class Extra(unittest.TestCase):
    def test_fault_routes(self):
        from recover import detect

        w = np.ones((8, 150, 6))
        w[1, :, 0] = 0
        w[2:8, np.arange(6), 1] = 0.5
        w[5, :, 3:] = 0
        self.assertEqual(detect(w).tolist(), [0, 1, 0, 0, 0, -1, 0, 0])

    def test_person_distance(self):
        from explore import distance

        q = np.array([[0.0, 0.0, 0.0]])
        ref = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.5, 0.0, 0.0]])
        assert_allclose(distance(ref, np.ones(4), np.array([1, 1, 2, 3]), q, np.ones(1)), [0.5])
