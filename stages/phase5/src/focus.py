"""Controlled expansion of the physical kernels in the fixed-order representation."""

from time import perf_counter
import numpy as np
from core import weight, gatefit, standard, geometry, stable, sq
from data import DATA, matrix, masks, run, state, savepred
from regular import scores
from metric import distance
from coupling import moments

DSET = [
    ("Spin50", 0.5, 0),
    ("Spin75", 0.75, 0),
    ("Spin90", 0.9, 0),
    ("VH50", 0, 0.5),
    ("VH75", 0, 0.75),
    ("Both50", 0.25, 0.25),
    ("Both80", 0.4, 0.4),
]
SSET = [
    ("B1", 0, 0, 0.8, 0.1),
    ("B2", 0, 0, 1.5, 0.1),
    ("B3", 0, 0, 1, 0.15),
    ("B4", 0, 0, 2, 0.05),
    ("V10", 0.1, 0, 1, 0.1),
    ("V30", 0.3, 0, 1, 0.1),
    ("V15", 0.15, 0, 1.5, 0.1),
    ("V10R", 0.1, 0, 2, 0.05),
    ("R10", 0, 0.1, 1, 0.1),
    ("VR", 0.1, 0.1, 1, 0.1),
    ("VR2", 0.15, 0.15, 1.5, 0.1),
]


def fast(z, t, y, g, bias, recipe=DSET):
    h, j = standard(z, t)
    if bias:
        w = stable(h, y, g)
        h, j = h * w, j * w
    M = np.vstack((h, j)).astype("f")
    B = sq(M, M[: len(z)]) / M.shape[1]
    u, v = moments(z), moments(t)
    S = distance(u["Spin"], v["Spin"])
    H = distance(u["VH"], v["VH"])
    return {k: scores(B * (1 - a - b) + a * S + b * H, len(z), y, g, 5, 0.35) for k, a, b in recipe}


def slow(z, t, y, g, recipe=SSET):
    u, v = moments(z), moments(t)
    V = distance(u["VH"], v["VH"])
    R = distance(u["Rate"], v["Rate"])
    B = 0.4 * distance(z, t) + 0.6 * distance(geometry(z)[0], geometry(t)[0])
    return {
        "sFine" + k: scores(B * (1 - a - b) + a * V + b * R, len(z), y, g, c, r)
        for k, a, b, c, r in recipe
    }


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "phys")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    rot, pt = [np.load(DATA / f"{track}_{k}.npy") for k in ["augment", "pitch"]]
    i = np.flatnonzero(tr & (y >= 3) & (y < 5))
    out = slow(np.vstack((X[i], rot[i])), X[va], np.tile(y[i] - 3, 2), np.tile(g[i], 2))
    i = np.flatnonzero(tr & (y < 3))
    q = weight(X[va], gatefit(X[i]))
    p, a = [
        fast(np.vstack((X[i], rep[i])), X[va], np.tile(y[i], 2), np.tile(g[i], 2), bias)
        for rep, bias in [(pt, False), (rot, True)]
    ]
    ref = np.load(state(track, e, "ref"))
    for k in p:
        out["d" + k] = p[k] * (1 - q) + a[k] * q
        out["d" + k + "Tilt"] = ref["p"] * (1 - q) + a[k] * q
        out["d" + k + "Mid"] = p[k] * (1 - q) + ref["a"] * q
    savepred(dest, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
