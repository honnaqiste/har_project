"""Scored explanatory contrasts. These do not feed nested selection."""

import numpy as np
from time import perf_counter
from core import standard, geometry, weight, gatefit, stable, sq
from regular import scores
from metric import distance
from spectrum import SLOTS, recover
from alternate import modified
from data import DATA, matrix, masks, run, state, savepred

SETS = {
    "Energy": [k for k in range(69) if k % 23 < 6],
    "Ratios": [k for k in range(69) if 6 <= k % 23 < 15],
    "Phase": [k for k in range(69) if k % 23 >= 15],
    "NoPhase": [k for k in range(69) if k % 23 < 15],
    "Low": range(23),
    "Step": range(23, 46),
    "Fast": range(46, 69),
    "NoLow": range(23, 69),
    "NoFast": range(46),
}


def subset(z, t, y, g, dyn, bias):
    x, q = recover(z), recover(t)
    if dyn:
        a, b = standard(x, q)
        if bias:
            h = stable(a, y, g)
            a, b = a * h, b * h
        mat = np.vstack((a, b)).astype("f")
        B = sq(mat, mat[: len(z)]) / mat.shape[1]
    else:
        B = 0.4 * distance(x, q) + 0.6 * distance(geometry(x)[0], geometry(q)[0])
    out = {}
    for k, indices in SETS.items():
        cols = np.asarray(SLOTS)[list(indices)]
        D = distance(z[:, cols], t[:, cols])
        out[k] = scores(0.65 * B + 0.35 * D, len(z), y, g, 5 if dyn else 1, 0.35 if dyn else 0.1)
    return out


def fit(args):
    track, e, refresh = args
    path = state(track, e, "ablate")
    if path.exists() and not refresh:
        return
    _, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    X = np.load(DATA / f"{track}_train_spec.npy")
    if e == "0":
        X = np.vstack((X, np.load(DATA / f"{track}_test_spec.npy")))
    rot, pt = [modified(X[f > 0], np.load(DATA / f"{track}_{k}.npy")) for k in ["augment", "pitch"]]
    i = np.flatnonzero(tr & (y >= 3) & (y < 5))
    s = subset(
        np.vstack((X[i], rot[i])), X[va], np.tile(y[i] - 3, 2), np.tile(g[i], 2), False, False
    )
    i = np.flatnonzero(tr & (y < 3))
    q = weight(X[va], gatefit(X[i]))
    p, a = [
        subset(np.vstack((X[i], rep[i])), X[va], np.tile(y[i], 2), np.tile(g[i], 2), True, bias)
        for rep, bias in [(pt, False), (rot, True)]
    ]
    out = {"abS" + k: v for k, v in s.items()}
    for k in p:
        out["abD" + k] = p[k] * (1 - q) + a[k] * q
    savepred(path, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
