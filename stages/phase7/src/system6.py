"""Shared fold context. A validated single 561-vector is enough for each model."""

import numpy as np
from scipy.special import expit
from sklearn.svm import SVC
from data import DATA, matrix, masks, state
from core import balance, standard, geometry, sq
from predict import fit_bank, predict
from spectrum import SLOTS, recover
from alternate import modified
from micro import restore


def extended(t, review, key):
    a = np.load(DATA / f"{t}_train_{key}.npy")
    return np.vstack((a, np.load(DATA / f"{t}_test_{key}.npy"))) if review else a


def refs(t, e):
    with np.load(state(t, e, "refs")) as z:
        return z["index"], z["Spectrum"]


def eligible(y):
    return (y == 3) | (y == 4)


def substitute(pred, margin):
    # Continuous decision score. No true class or target cohort statistic.
    out = pred.copy()
    q = eligible(pred.argmax(1))
    s = expit(4 * margin[q])
    out[q, 3] = s
    out[q, 4] = 1 - s
    return out


def signed(h):
    return np.where(h == 0, 1.0, -1.0)


class Context:
    def __init__(self, t, e, suffix="M", seed=0):
        self.t, self.e = t, e
        self.review = e == "0"
        _, self.m, self.y, self.g, self.f = matrix(t, self.review)
        if e == "all":
            self.tr = np.ones(len(self.g), bool)
            self.va = ~self.tr
        elif e.startswith("s"):
            self.va = self.g == int(e[1:])
            self.tr = ~self.va
        else:
            self.tr, self.va = masks(self.f, self.g, e)
        assert not set(self.g[self.tr]) & set(self.g[self.va])
        self.train = np.flatnonzero(self.tr & eligible(self.y))
        self.test = np.flatnonzero(self.va)
        self.Y = self.y[self.train] - 3
        self.G = self.g[self.train]
        self.F = self.f[self.train]
        self.v = extended(t, self.review, suffix)
        self.s = restore(self.v)
        if seed:
            with np.load(DATA / f"{t}_rot_{seed}.npz") as w:
                self.rot, self.pt = w["r"], w["p"]
        else:
            self.rot, self.pt = [
                np.load(DATA / f"{t}_{k}.npy", mmap_mode="r") for k in ["augment", "pitch"]
            ]
        self.seed = seed
        self.aug = modified(self.s[self.train], self.rot[self.train])

    def root(self):
        j = np.flatnonzero(self.tr)
        model = fit_bank(self.s[j], self.y[j], self.g[j], self.rot[j], self.pt[j])
        return predict(model, self.s[self.test])

    def route(self):
        key = state(self.t, self.e, "route" + str(self.seed))
        if not key.exists():
            h = self.root()
            if len(self.e) == 1 and not self.seed:
                idx, p = refs(self.t, self.e)
                assert np.array_equal(idx, self.test) and np.array_equal(h.argmax(1), p.argmax(1))
            np.savez(key, index=self.test, p=h)
        with np.load(key) as z:
            assert np.array_equal(z["index"], self.test)
            return z["p"]

    def split(self, x, aug=None, rotate=True):
        a = x[self.train]
        b = x[self.test]
        return (np.vstack((a, aug if aug is not None else a)) if rotate else a), b

    def labels(self, rotate=True):
        return (np.tile(self.Y, 2), np.tile(self.G, 2)) if rotate else (self.Y, self.G)

    def controls(self):
        def get(split):
            with np.load(DATA / f"{self.t}_{split}_controls.npz") as s:
                return {
                    k: np.column_stack([s[n] for n in s if n.startswith(k)])
                    for k in ["T15", "T50", "T75", "PermA", "PermB", "ShiftC"]
                }

        x = get("train")
        if self.review:
            y = get("test")
            x = {k: np.vstack((a, y[k])) for k, a in x.items()}
        return x

    def basic(self, rotate=True):
        a, b = self.split(self.s, self.aug, rotate)
        x, t = recover(a), recover(b)
        return {"O": (x, t), "G": (geometry(x)[0], geometry(t)[0]), "S": (a[:, SLOTS], b[:, SLOTS])}


def dist(a, b):
    u, v = standard(a, b)
    z = np.ascontiguousarray(np.vstack((u, v)), dtype="f")
    return sq(z, z[: len(a)]) / z.shape[1]


def base(ctx, rotate=True):
    d = ctx.basic(rotate)
    return 0.65 * (0.4 * dist(*d["O"]) + 0.6 * dist(*d["G"])) + 0.35 * dist(*d["S"])


def svm(d, y, g, c=1.0, gamma=0.1, w=None, return_train=False):
    n = len(y)
    K = np.exp(-gamma * d)
    z = np.asarray(K[:n], order="C", dtype=float)
    a = balance(y, g) if w is None else w
    clf = SVC(C=c, kernel="precomputed", tol=0.001).fit(z, y == 0, sample_weight=a)
    m = K[:, clf.support_] @ clf.dual_coef_[0] + clf.intercept_[0]
    return m if return_train else m[n:]


def write(ctx, kind, outputs):
    data = {k: np.asarray(z, dtype=float) for k, z in outputs.items()}
    assert all(np.isfinite(z).all() and z.shape == (len(ctx.test),) for z in data.values())
    np.savez_compressed(state(ctx.t, ctx.e, kind), index=ctx.test, **data)
