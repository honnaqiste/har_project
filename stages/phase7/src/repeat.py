"""End to end refits. Every hardness annotation is recomputed inside its own training pool."""

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
from scipy.spatial.transform import Rotation
import pandas as pd
import numpy as np
import sys
from data import FOLDS, matrix, state, DATA
from prepare import extract, RES, ROOT
from system6 import Context, substitute, dist, svm
from micro import PLACE, raw
from resample import train_data, features
from core import balance
from tune import PROFILES
from domain import inner_margins


def rot_seed(arg):
    t, k = arg
    dst = DATA / f"{t}_rot_{k}.npz"
    if dst.exists():
        return
    w = raw(t, "train")

    def rotate(q):
        a = (w.reshape(len(w), -1, 3) @ q.as_matrix().transpose(0, 2, 1)).reshape(w.shape)
        return np.vstack([extract(z)[0] for z in np.array_split(a, 36)])

    r = rotate(
        Rotation.from_rotvec(
            np.random.default_rng(410 + k).normal(size=(len(w), 3)) * np.deg2rad([6, 12, 6])
        )
    )
    p = rotate(
        Rotation.from_euler(
            "y", np.random.default_rng(659 + k).choice([-1.0, 1.0], len(w)) * 15, degrees=True
        )
    )
    np.savez(dst, r=r, p=p)
    print("copies", t, k, flush=True)


def training_flags(c):
    a = c.s[c.train]
    b = c.v[c.train][:, PLACE[36:52]]
    m = np.full(len(c.Y), np.nan)
    for fold in np.unique(c.F):
        j = c.F != fold
        assert not (set(c.G[j]) & set(c.G[~j]))
        train = np.vstack((a[j], c.aug[j]))
        d = np.vstack((b[j], b[j]))
        x = features(train, np.zeros((len(train), 55)))
        q = features(a[~j], np.zeros((sum(~j), 55)))
        base = 0.65 * (0.4 * dist(x[0], q[0]) + 0.6 * dist(x[1], q[1])) + 0.35 * dist(x[2], q[2])
        m[~j] = svm(0.7 * base + 0.3 * dist(d, b[~j]), np.tile(c.Y[j], 2), np.tile(c.G[j], 2))
    assert np.isfinite(m).all()
    h = m * (1 - 2 * c.Y) < 0
    return h


FOUR = ["SplitHard", "QuietHard", "HybridSplitHard", "HybridQuietSoft"]


def fixed(c):
    bad = training_flags(c)
    out = {}
    q = features(c.s[c.test], c.v[c.test][:, PLACE])
    for mode in ["base", "hybrid"]:
        s, d, y, g, hit = train_data(c, mode, bad)
        a = features(s, d)
        ds = [0, 0]
        tags = ["Split", "Quiet"]
        for i, (x, b) in enumerate(zip(a, q)):
            if i == 6:
                break
            mat = dist(x, b)
            for j, k in enumerate(tags):
                if PROFILES[k][i]:
                    ds[j] += PROFILES[k][i] * mat
            del mat
        for j, t in enumerate(tags):
            hard = mode == "base" or j == 0
            name = ("Hybrid" if mode == "hybrid" else "") + t + ("Hard" if hard else "Soft")
            w = balance(y, g) * (1 + hit) if hard else balance(y, g)
            out[name] = svm(ds[j], y, g, 5, 0.05, w=w / w.mean() if hard else None)
        del ds
    out["Quartet"] = sum(out[k] for k in FOUR) / 4
    return out
