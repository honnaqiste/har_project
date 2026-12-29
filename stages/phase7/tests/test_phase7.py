"""Small file and inference tests. No access to evaluation data beyond six demo windows."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from prepare import pairs, intervals
from paths import unpack, SPARE, direction, FREE
from serve7 import Predictor, vector, extra
from micro import encode, restore
from spectrum import transform
from delta import delta
from still import seven
from probes import probe
from scipy.spatial.transform import Rotation
from base import keys, group_assignment, IDS
from data import masks


def demo(t):
    return np.load(R / "examples" / f"{t}_windows.npy")


class Contract(unittest.TestCase):
    def test_window(self):
        w = demo("raw3")
        for a in [
            w[:0],
            w[:, :149],
            w[:, :128],
            w[:, :, :5],
            np.array([np.nan] * 900).reshape(150, 6),
        ]:
            with self.assertRaises(ValueError):
                vector(a)
        v = vector(w)
        self.assertEqual(v.shape, (6, 561))
        for r in [v[0], v[:, :560], v[:0], np.full((2, 561), np.inf)]:
            with self.assertRaises(ValueError):
                unpack(r)
        self.assertEqual(len(intervals(0, 149)), 0)
        self.assertEqual(list(intervals(0, 225)), [0, 75])

    def test_column_map(self):
        for t in ["raw3", "bridge"]:
            w = demo(t)
            x = vector(w)
            s = transform(w)
            q = encode(s, w, delta)[0]
            u = unpack(x)
            self.assertEqual(len(set(SPARE)), 11)
            np.testing.assert_allclose(u[:, FREE], q[:, FREE], rtol=0, atol=1e-10)
            np.testing.assert_allclose(restore(u), s, rtol=0, atol=1e-10)
            np.testing.assert_allclose(x[:, SPARE[:7]], seven(w)["Flex"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(x[:, SPARE[7:]], probe(w)["dStep2"], rtol=0, atol=1e-10)
            np.testing.assert_allclose(x, np.vstack([vector(z) for z in w]), atol=1e-10)
            a = x.copy()
            a[:, SPARE] = 5
            np.testing.assert_array_equal(restore(unpack(a)), restore(u))

    def test_invariance(self):
        w = demo("bridge")
        q = Rotation.from_euler("xyz", [10, 5, -15], degrees=True).as_matrix()
        a = (w.reshape(-1, 3) @ q.T).reshape(w.shape)
        np.testing.assert_allclose(extra(w), extra(a), rtol=1e-8, atol=1e-8)
        x = w[:, :, 0]
        y = w[:, :, 4]
        np.testing.assert_allclose(direction(x, y), -direction(x[:, ::-1], y[:, ::-1]), atol=1e-10)

    def test_regroup(self):
        for k in range(1, 6):
            g = np.repeat(IDS, 8)
            f = group_assignment(k, g)
            for e in keys("cv") + keys("inner"):
                a, b = masks(f, g, e)
                self.assertFalse(set(g[a]) & set(g[b]))
                self.assertTrue((a | b).all())
        self.assertEqual((len(keys("groups")), len(keys("seeds")), len(keys("loso"))), (25, 20, 21))

    def test_bridge(self):
        a = np.random.default_rng(307).normal(size=(256, 6))
        w = np.stack([a[:128], a[64:192], a[128:256]])
        m = pd.DataFrame(dict(y=[3, 3, 3], subject=[11] * 3))
        idx, x, _ = pairs(w, m)
        np.testing.assert_array_equal(x[0], a[:150])
        self.assertEqual(len(idx), 2)
        for change in ("subject", "y", "one_value", "ambiguous"):
            u = w.copy()
            v = m.copy()
            if change in ("subject", "y"):
                v.loc[0, change] += 1
            if change == "one_value":
                u[0, 112, 5] += 1.0e-12
            if change == "ambiguous":
                u[2, :64] = u[1, :64]
            idx, _, _ = pairs(u, v)
            self.assertNotIn(0, idx)

    @unittest.skipUnless((R / "models" / "bridge_gait.npz").is_file(), "Full model files required")
    def test_prediction(self):
        for t in ["raw3", "bridge"]:
            p = Predictor(t)
            w = demo(t)
            x = vector(w)
            y = pd.read_csv(R / "examples" / f"{t}_labels.csv").prediction
            np.testing.assert_array_equal(p.predict(x), y)
            np.testing.assert_array_equal(p.predict(x[::-1]), y.values[::-1])
            self.assertEqual(p.predict(vector(w[0]))[0], y.iloc[0])
            np.testing.assert_allclose(p.scores(x).sum(1), 1)
            with self.assertRaises(ValueError):
                p.predict(w[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
