"""Additional strong six-class controls, including matched rotation and geometry."""

import numpy as np
from data import DATA, run, matrix, masks, state, savepred
from models import balance, kernel
from geometry import geometry, standard


def mix(a, b):
    n = a.shape[1] + b.shape[1]
    return np.column_stack([a * np.sqrt(0.4 * n / a.shape[1]), b * np.sqrt(0.6 * n / b.shape[1])])


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "flat")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    aug = np.load(DATA / f"{track}_augment.npy")
    x = X[tr]
    t = X[va]
    w = balance(y[tr], g[tr])
    a, b = standard(x, t)
    out = {"FlatClean": kernel(a, b, y[tr], 5, 0.35, w)}
    i, j = standard(geometry(x)[0], geometry(t)[0])
    out["FlatGravity"] = kernel(mix(a, i), mix(b, j), y[tr], 5, 0.35, w)
    x = np.vstack([x, aug[np.flatnonzero(tr)]])
    label = np.tile(y[tr], 2)
    w = np.tile(w, 2)
    a, b = standard(x, t)
    out["FlatAug"] = kernel(a, b, label, 5, 0.35, w)
    i, j = standard(geometry(x)[0], geometry(t)[0])
    out["FlatAlign"] = kernel(mix(a, i), mix(b, j), label, 5, 0.35, w)
    savepred(dest, va, out)
    print(track, e, flush=True)


if __name__ == "__main__":
    run(fit)
