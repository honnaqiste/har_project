"""Exploratory smooth kernels in the unchanged feature space."""

from time import perf_counter
import numpy as np
from core import geometry, standard, sq, stable, gatefit, weight
from mkl import predict_gram
from metric import distance, axes
from data import DATA, matrix, masks, run, state, savepred

SS = [
    ("Flat", 0.4, 0, 0.1, 0.1),
    ("S1", 0.4, 0, 0.25, 0.1),
    ("S2", 0.4, 0, 0.5, 0.1),
    ("S3", 0.4, 0, 1, 0.05),
    ("S4", 0.4, 0, 1, 0.02),
    ("S5", 0.4, 0, 5, 0.02),
    ("Original", 1, 0, 1, 0.1),
    ("I20", 0.8, 0, 1, 0.1),
    ("I80", 0.2, 0, 1, 0.1),
    ("I90", 0.1, 0, 1, 0.1),
    ("I100", 0, 0, 1, 0.1),
    ("I80soft", 0.2, 0, 0.25, 0.1),
    ("Y20", 0.4, 0.2, 1, 0.1),
    ("Y50", 0.4, 0.5, 1, 0.1),
    ("Y80", 0.4, 0.8, 1, 0.1),
    ("LowY", 0.4, 0.3, 0.25, 0.1),
    ("I80Y", 0.2, 0.3, 1, 0.1),
]
DD = [
    ("Smooth", 1, 0.1),
    ("Mid", 5, 0.12),
    ("Soft", 2, 0.35),
    ("Strong", 15, 0.35),
    ("Tight", 5, 0.75),
]


def scores(d, n, y, g, c, b):
    k = np.exp(-b * d)
    return predict_gram(k[:n], k[n:], y, g, c)


def static(z, t, y, g, recipe=SS):
    projection = distance(geometry(z)[0], geometry(t)[0])
    A = distance(z, t)
    Y = distance(axes(z)[0], axes(t)[0])
    return {
        "sSm" + tag: scores((A * a + projection * (1 - a)) * (1 - b) + Y * b, len(z), y, g, c, r)
        for tag, a, b, c, r in recipe
    }


def dynamic(z, t, y, g, bias):
    a, b = standard(z, t)
    if bias:
        h = stable(a, y, g)
        a, b = a * h, b * h
    x = np.vstack((a, b)).astype("f")
    d = sq(x, x[: len(z)]) / x.shape[1]
    return {"d" + k: scores(d, len(z), y, g, c, r) for k, c, r in DD}


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "dynamic")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    rot, pt = [np.load(DATA / f"{track}_{k}.npy") for k in ["augment", "pitch"]]
    idx = np.flatnonzero(tr & (y >= 3) & (y < 5))
    z = np.vstack((X[idx], rot[idx]))
    out = static(z, X[va], np.tile(y[idx] - 3, 2), np.tile(g[idx], 2))
    idx = np.flatnonzero(tr & (y < 3))
    q = weight(X[va], gatefit(X[idx]))
    p, a = [
        dynamic(np.vstack((X[idx], rep[idx])), X[va], np.tile(y[idx], 2), np.tile(g[idx], 2), bias)
        for bias, rep in [(False, pt), (True, rot)]
    ]
    for k in p:
        out[k] = p[k] * (1 - q) + a[k] * q
        out[k + "P"] = p[k]
        out[k + "A"] = a[k]
    savepred(dest, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
