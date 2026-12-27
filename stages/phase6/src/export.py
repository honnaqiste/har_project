"""Replay-compatible NPZ writer. Uses the exact training distance routine of the locked scorer.

The original export path in serve.py is retained in the pre-review snapshot. With some
column slices NumPy's column-major reductions slightly change libsvm's stopping point.
This writer takes the same row-major route as system6.dist, using training rows only.
"""

import numpy as np
import sys
from sklearn.svm import SVC
from serve import SPECS, recipe
from predict import fit_bank
from core import Rank, balance
from system6 import Context, dist
from resample import features, train_data
from repeat import training_flags
from prepare import ROOT


def fit(t):
    c = Context(t, "all", "Q")
    # Evaluation is rooted in the exact S reconstructed from the 561 columns.
    # Original floating point identities are reversible up to rounding, not bitwise.
    j = np.flatnonzero(c.tr)
    bank = fit_bank(c.s[j], c.y[j], c.g[j], c.rot[j], c.pt[j])
    np.savez_compressed(ROOT / "models" / f"{t}_spectrum.npz", **bank)
    del bank
    bad = training_flags(c)
    arrays = {}
    for mode, keys in SPECS.items():
        if t == "raw3" and mode == "tilt":
            continue
        a, b, y, g, h = train_data(c, mode, bad)
        n = len(y)
        vv = features(a, b)[:6]
        grams = {k: 0 for k in ["Split", "Quiet"]}
        trans = []
        for j, x in enumerate(vv):
            r = Rank().fit(x)
            arrays[mode + "rank" + str(j)] = r.sorted
            trans.append(np.ascontiguousarray(r.transform(x), dtype="f"))
            # Reuse one training row as a dummy query. It does not enter the Gram matrix.
            d = dist(x, x[:1])[:n]
            for key in grams:
                grams[key] += d * recipe(key)[0][j]
            del d
        sv = np.zeros(n, bool)
        cs = {}
        for name in keys:
            w = balance(y, g)
            if "Hard" in name:
                w *= 1 + h
                w /= w.mean()
            gram = grams["Split" if "Split" in name else "Quiet"]
            cost = 3 if name.endswith("Sharp") else 5
            clf = SVC(kernel="precomputed", C=cost, tol=0.001).fit(
                np.exp(-recipe(name)[1] * gram).astype("d"), y == 0, sample_weight=w
            )
            sv[clf.support_] = True
            cs[name] = np.zeros(n)
            cs[name][clf.support_] = clf.dual_coef_[0]
            arrays[name + "bias"] = clf.intercept_[0]
        for name, v in cs.items():
            arrays[name + "c"] = v[sv]
        for j, v in enumerate(trans):
            arrays[mode + "sv" + str(j)] = v[sv]
        print(t, mode, n, int(sv.sum()), flush=True)
        del gram, grams
    np.savez_compressed(ROOT / "models" / f"{t}_micro.npz", **arrays)


if __name__ == "__main__":
    fit(sys.argv[1])
