import unittest
import sys
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "src"))
import calibrate as ca
from prepare import pairs
from serve7 import vector
from paths import unpack
from micro import restore
from spectrum import recover
from features import extract


class Validation(unittest.TestCase):
    def test_size(self):
        for a in [
            np.zeros((128, 6)),
            np.zeros((149, 6)),
            np.zeros((151, 6)),
            np.zeros((150, 5)),
            np.full((150, 6), np.nan),
        ]:
            with self.assertRaises(ValueError):
                vector(a)
        for x in [np.zeros((3, 560)), np.full((3, 561), np.inf)]:
            with self.assertRaises(ValueError):
                unpack(x)

    def test_contract(self):
        for k in ["raw3", "bridge"]:
            x = np.loadtxt(BASE / "examples" / f"{k}_window.csv", delimiter=",")
            v = vector(x)
            self.assertEqual(v.shape, (1, 561))
            np.testing.assert_allclose(
                v[0],
                np.loadtxt(BASE / "examples" / f"{k}_vector.csv", delimiter=","),
                rtol=1e-8,
                atol=1e-9,
            )
            np.testing.assert_allclose(recover(restore(unpack(v))), extract(x[None])[0], atol=1e-10)
            np.testing.assert_allclose(v[0], vector(np.stack((x[::-1], x)))[1], atol=1e-10)

    def test_pair_continuity(self):
        x = np.arange(192 * 6).reshape(192, 6).astype(float)
        w = np.stack((x[:128], x[64:]))
        m = pd.DataFrame(dict(y=[3, 3], subject=[2, 2]))
        np.testing.assert_array_equal(pairs(w, m)[1][0], x[:150])
        self.assertEqual(len(pairs(w, m.assign(subject=[2, 3]))[0]), 0)
        self.assertEqual(len(pairs(w, m.assign(y=[3, 2]))[0]), 0)
        self.assertEqual(len(pairs(w[[0, 1, 1]], m.loc[[0, 1, 1]])[0]), 0)
        w[1, 2, 4] += 1e-8
        self.assertEqual(len(pairs(w, m)[0]), 0)

    def test_ties(self):
        s = np.array([1.0, 0.5, 0.5, 0.5])
        self.assertEqual(ca.threshold(s, 50), 0.5)
        np.testing.assert_allclose(ca.risk(s, np.array([0, 0, 1, 0])), [0, 1 / 6, 2 / 9, 1 / 4])

    def test_no_test_label(self):
        with tempfile.TemporaryDirectory() as dst:
            d = Path(dst)
            src = BASE / "results/scores"
            for f in src.glob("raw3_*.npz"):
                shutil.copy(f, d)

            def get():
                f, inn, out, _ = next(x for x in ca.chunks(d, "raw3") if x[0] == 1)
                cfg = ca.fit(inn[ca.COLS].values, inn.y.values, inn.subject.values)
                return cfg, ca.measures(ca.apply(out[ca.COLS].values, cfg))

            config, p = get()
            # Change every held-out label, including duplicated appearances in a double exclusion.
            for f in d.glob("raw3_*1*.npz"):
                with np.load(f) as z:
                    k = dict(z)
                ix = k["fold"] == 1
                k["y"][ix] = k["y"][ix] % 6 + 1
                np.savez_compressed(f, **k)
            cfg2, q = get()
            self.assertEqual(config, cfg2)
            for key in p:
                np.testing.assert_array_equal(p[key], q[key])
            with np.load(d / "raw3_12.npz") as z:
                k = dict(z)
            k["train"] = np.append(k["train"], k["subject"][0])
            np.savez_compressed(d / "raw3_12.npz", **k)
            with self.assertRaises(ValueError):
                get()

    def test_probability(self):
        for tr in ["raw3", "bridge"]:
            for _, inn, out, trace in ca.chunks(BASE / "results/scores", tr):
                self.assertFalse(set(inn.subject) & set(out.subject))
                self.assertEqual(len(trace), 5 if out.fold.iloc[0] == 0 else 4)
                p = out[ca.COLS].values
                for t in [0.1, 1, 10]:
                    q = ca.scale(p, t)
                    np.testing.assert_allclose(q.sum(1), 1)
                    self.assertTrue((q > 0).all())
                    np.testing.assert_array_equal(q.argmax(1), p.argmax(1))


if __name__ == "__main__":
    unittest.main()
