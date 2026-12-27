"""Only training examples are rotated. Validation goes through the same 561-column interface."""

import numpy as np
from scipy.spatial.transform import Rotation
from data import DATA, masks, matrix, savepred, state, run
from prepare import joined, extract
from geometry import standard, geometry
from models import balance, kernel


def cache(track):
    path = DATA / f"{track}_augment.npy"
    if path.exists():
        return
    if track == "raw3":
        w = np.load(DATA / "windows_train.npy")
    else:
        _, _, w, _ = joined("train")
    # Paired rotations, both sensors at once. No training label used in the transform.
    r = np.random.default_rng(410)
    rotvec = r.normal(size=(len(w), 3)) * np.deg2rad([6, 12, 6])
    rot = Rotation.from_rotvec(rotvec).as_matrix()
    z = (w.reshape(len(w), -1, 3) @ rot.transpose(0, 2, 1)).reshape(w.shape)
    v = np.vstack([extract(z[i : i + 192])[0] for i in range(0, len(z), 192)])
    assert v.shape == (len(w), 561)
    np.save(path, v)


def predictor(x, t, y, g, aug, node):
    i = 0 if node == "d" else 3
    y = y - i
    a = np.vstack([x, aug])
    y2, g2 = np.tile(y, 2), np.tile(g, 2)
    w = balance(y2, g2)
    q, b = standard(a, t)
    p = kernel(q, b, y2, 5, 0.35, w)
    # Mix the normalized input kernel distance with its gravity-projected representation.
    v, vt = standard(geometry(a)[0], geometry(t)[0])

    def mix(a, b):
        n = a.shape[1] + b.shape[1]
        return np.column_stack(
            [a * np.sqrt(0.4 * n / a.shape[1]), b * np.sqrt(0.6 * n / b.shape[1])]
        )

    j = kernel(mix(q, v), mix(b, vt), y2, 5, 0.35, w)
    clean = kernel(*standard(x, t), y, 5, 0.35, balance(y, g))
    return {node + "Aug": p, node + "Align": j, node + "Clean": clean}


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "rot")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    aug = np.load(DATA / f"{track}_augment.npy")
    out = {}
    for node, group in [("d", y < 3), ("s", (y >= 3) & (y < 5))]:
        use = np.flatnonzero(tr & group)
        assert np.all(f[use] > 0)
        out.update(predictor(X[use], X[va], y[use], g[use], aug[use], node))
    savepred(dest, va, out)
    print(track, e, tr.sum(), va.sum(), flush=True)


if __name__ == "__main__":
    import sys

    cache(sys.argv[1])
    run(fit)
