"""Fast input, isolation, metric, and interface checks, no dataset download."""

import unittest
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from features import extract
from spectrum import transform, recover, SLOTS, cross
from core import Rank, combine
from data import masks
from evaluate import report, compare
from prepare import pairs, intervals
from alternate import LEFT, posture
from predict import predict
import pandas as pd


class Contract(unittest.TestCase):
    def setUp(self):
        self.w = np.random.default_rng(235).normal(0, 0.12, (5, 150, 6))
        self.w[:, :, 0] += 1.0

    def test_width(self):
        x, names = extract(self.w)
        z = transform(self.w)
        self.assertEqual(len(set(names)), 561)
        self.assertEqual(x.shape, (5, 561))
        self.assertEqual(z.shape, (5, 561))
        self.assertEqual(len(set(SLOTS)), 69)
        np.testing.assert_array_equal(x[:, LEFT], z[:, LEFT])
        np.testing.assert_allclose(recover(z), x, atol=2e-11)

    def test_one(self):
        for f in [lambda w: extract(w)[0], transform]:
            np.testing.assert_allclose(f(self.w[2:3])[0], f(self.w[::-1])[2], atol=1e-10)

    def test_common_rotation(self):
        r = Rotation.from_rotvec([0.4, 0.2, -0.9]).as_matrix()
        w = (self.w.reshape(-1, 3) @ r.T).reshape(self.w.shape)
        np.testing.assert_allclose(cross(w)[0], cross(self.w)[0], rtol=1e-9, atol=1e-11)

    def test_boundary(self):
        for w in [
            self.w[:, :149],
            self.w[:, :, :5],
            np.zeros((1, 128, 6)),
            np.zeros((0, 150, 6)),
            np.full((1, 150, 6), np.nan),
        ]:
            with self.assertRaises(ValueError):
                transform(w)
        for x in [np.ones((1, 560)), np.zeros((0, 561)), np.full((1, 561), np.inf)]:
            with self.assertRaises(ValueError):
                predict({}, x)
        self.assertTrue(np.isfinite(transform(np.zeros((1, 150, 6)))).all())
        self.assertEqual(list(intervals(12, 162)), [12])
        self.assertEqual(list(intervals(8, 157)), [])

    def test_context(self):
        r = Rank().fit(np.arange(15).reshape(5, 3))
        np.testing.assert_array_equal(
            r.transform(np.array([[1, 2, 3]]))[0],
            r.transform(np.array([[1000, 0, 250], [1, 2, 3]]))[1],
        )

    def test_groups(self):
        g = np.repeat([2, 4, 9, 1, 7, 12], 2)
        f = np.repeat(np.arange(6), 2)
        for e in ("0", "1", "13", "25"):
            tr, va = masks(f, g, e)
            self.assertFalse(set(g[tr]) & set(g[va]))
            self.assertNotIn(0, f[tr])
        with self.assertRaises(AssertionError):
            masks(np.array([1, 2]), np.array([1, 1]), "1")

    def test_identity(self):
        w = self.w[0]
        a = np.vstack([w, np.zeros((42, 6))])
        s = np.array([a[:128], a[64:192], a[:128] + 1])
        meta = pd.DataFrame({"subject": [1, 1, 2], "y": [2, 2, 2]})
        idx, out, info = pairs(s, meta)
        self.assertEqual(idx.tolist(), [0])
        np.testing.assert_array_equal(out[0], w)
        s[1, 0, 0] += 0.01
        self.assertEqual(pairs(s, meta)[2]["kept"], 0)

    def test_route(self):
        z = np.zeros((3, 561))
        z[0, 40] = z[1, 40] = 1
        z[2, 41] = 1
        r = posture(z, np.array([1, 0, 0]))
        p = combine(r, np.tile([0, 1, 0], (3, 1)), np.tile([1, 0], (3, 1)))
        self.assertEqual(p.argmax(1).tolist(), [1, 3, 5])

    def test_pairs(self):
        g = np.repeat([1, 2], 6)
        y = np.tile(np.arange(6), 2)
        h = y.copy()
        h[1] = 2
        b = y.copy()
        b[2] = 3
        b[4] = 3
        z = compare(y, g, h, b, np.array([[2, 0], [1, 1], [0, 2]]))
        self.assertEqual((z["correct"], z["hurt"]), (2, 1))
        self.assertAlmostEqual(z["delta"], 1 / 12)
        self.assertEqual(report(y, h, g)["errors"], 1)

    def test_counts(self):
        p = Path(__file__).resolve().parents[1]
        for t, n in [("raw3", 6191), ("bridge", 6752)]:
            z = pd.read_csv(p / f"inputs/{t}_cv_p4.csv")
            self.assertEqual(len(z), n)
            self.assertEqual(z.groupby("subject").fold.nunique().max(), 1)
            r = pd.read_csv(p / f"inputs/{t}_review_p4.csv")
            self.assertFalse(set(z.subject) & set(r.subject))


if __name__ == "__main__":
    unittest.main()
