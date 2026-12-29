from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from micro import PLACE, restore, transform, abc
from spectrum import transform as prior
from delta import delta
from serve import encode
from prepare import intervals, pairs
from selection import choose, verify
from data import masks
from analysis import report, conf, paired
from system6 import substitute
from core import Rank


class Contract(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(236)
        self.x = rng.normal(0, 0.02, (6, 150, 6))
        self.x[:, :, 0] += 1

    def test_width(self):
        w = self.x
        old = prior(w)
        self.assertEqual(len(set(PLACE)), 55)
        keep = np.setdiff1d(np.arange(561), PLACE)
        for u in [encode(w), transform(w)]:
            self.assertEqual(u.shape, (6, 561))
            np.testing.assert_array_equal(u[:, keep], old[:, keep])
            np.testing.assert_allclose(restore(u), old, atol=1e-11)

    def test_bad_shape(self):
        for a in [self.x[:, :128], self.x[:, :149], self.x[:, :, :5], self.x[:0], self.x * np.nan]:
            with self.assertRaises(ValueError):
                encode(a)
        for a in [np.ones((2, 560)), np.ones((0, 561)), np.full((3, 561), np.inf)]:
            with self.assertRaises(ValueError):
                restore(a)

    def test_zeros(self):
        a = encode(np.zeros_like(self.x))
        self.assertTrue(np.isfinite(restore(a)).all())

    def test_no_context(self):
        np.testing.assert_allclose(encode(self.x[2:3]), encode(self.x[::-1])[3:4], atol=1e-11)
        r = Rank().fit(np.arange(15).reshape(5, 3))
        np.testing.assert_allclose(
            r.transform(np.array([[4.0, 3.0, 1.0]]))[0],
            r.transform(np.array([[7.0, 5.0, 9.0], [4.0, 3.0, 1.0]]))[1],
        )

    def test_common_rotation(self):
        w = self.x
        u = Rotation.from_rotvec([0.51, -0.66, 0.33]).as_matrix()
        v = (w.reshape(-1, 3) @ u.T).reshape(w.shape)
        for f in (abc, delta):
            np.testing.assert_allclose(f(w)[0], f(v)[0], atol=1e-10, rtol=1e-8)

    def test_reversal(self):
        np.testing.assert_allclose(delta(self.x)[0], delta(self.x[:, ::-1])[0], atol=1e-10)

    def test_routing(self):
        pred = np.eye(6)
        t = substitute(pred, np.array([-2, -2, -2, -2, 2, 2]))
        self.assertEqual(t.argmax(1).tolist(), [0, 1, 2, 4, 3, 5])
        np.testing.assert_allclose(t.sum(1), 1)

    def test_group_and_triple(self):
        g = np.repeat([1, 2, 3, 4, 5, 6], 2)
        f = np.repeat(np.arange(6), 2)
        for e in ("0", "1", "13", "124"):
            a, b = masks(f, g, e)
            self.assertFalse(set(g[a]) & set(g[b]))
            self.assertFalse(0 in f[a])
        with self.assertRaises(AssertionError):
            masks(np.array([1, 2]), np.array([1, 1]), "1")

    def test_150(self):
        self.assertEqual(list(intervals(7, 157)), [7])
        self.assertFalse(list(intervals(7, 156)))
        a = np.vstack((self.x[0], np.zeros((42, 6))))
        x = np.stack((a[:128], a[64:192]))
        b = pd.DataFrame(dict(subject=[1, 1], y=[4, 4]))
        np.testing.assert_equal(pairs(x, b)[1][0], a[:150])
        x[1, 0, 1] += 0.1
        self.assertEqual(len(pairs(x, b)[0]), 0)

    def test_strict_limit(self):
        for n, cap in [(6191, 61), (6752, 67), (100, 0)]:
            self.assertLess(100 * cap, n)
            self.assertGreaterEqual(100 * (cap + 1), n)
        y = np.arange(6)
        h = y.copy()
        h[4] = 3
        v = y.copy()
        v[3] = 4
        g = np.repeat([1, 2], 3)
        self.assertEqual(report(conf(y, h, g))["stand_to_sit"], 1)
        d = paired(y, h, g, v, np.ones((2, 2)))
        self.assertEqual((d["correct"], d["hurt"], d["net"]), (1, 1, 0))

    def test_locks(self):
        for t in ["raw3", "bridge"]:
            w = verify(t)
            self.assertEqual(set(w), set("012345"))
            df = pd.read_csv(
                Path(__file__).resolve().parents[1] / "results" / f"{t}_inner.csv",
                float_precision="round_trip",
            )
            for i in range(6):
                self.assertEqual(choose(df[df.outer == i]), w[str(i)])


if __name__ == "__main__":
    unittest.main()
