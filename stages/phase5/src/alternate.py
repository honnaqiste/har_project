"""S561 extension. All train and validation calls receive the alternative code only."""

from time import perf_counter
import numpy as np
from core import geometry, stable, standard, gatefit, weight, sq
from regular import scores
from metric import distance
from spectrum import SLOTS, recover
from data import DATA, matrix, masks, run, state, savepred
from sklearn.svm import SVC
from core import balance

LEFT = np.setdiff1d(np.arange(561), SLOTS)


def posture(t, p):
    u = t[:, 40] / np.maximum(1e-12, np.linalg.norm(t[:, 40:43], axis=1))
    return np.column_stack(
        [
            np.repeat(p[:, None] / 3, 3, axis=1),
            np.repeat(((1 - p) * (u > np.cos(np.deg2rad(67.5))))[:, None] / 2, 2, axis=1),
            (1 - p) * (u <= np.cos(np.deg2rad(67.5))),
        ]
    )


def group(x, t, y, g):
    a, b = standard(x[:, LEFT], t[:, LEFT])
    c = SVC(C=5, gamma=0.35 / a.shape[1]).fit(a, y < 3, sample_weight=balance(y, g))
    return posture(t, (c.decision_function(b) > 0).astype(float))


def modified(V, rep):
    # Gravity-aligned spectra are invariant to one common proper rotation of all six axes.
    a = rep.copy()
    a[:, SLOTS] = V[:, SLOTS]
    return a


def spec_bank(a, b, t, y, g, dyn, bias=False):
    z = np.vstack((a, b))
    n = len(z)
    x, q = recover(z), recover(t)
    y, g = np.tile(y, 2), np.tile(g, 2)
    if dyn:
        h, j = standard(x, q)
        if bias:
            r = stable(h, y, g)
            h, j = h * r, j * r
        mat = np.vstack((h, j)).astype("f")
        B = sq(mat, mat[:n]) / mat.shape[1]
    else:
        B = 0.4 * distance(x, q) + 0.6 * distance(geometry(x)[0], geometry(q)[0])
    Z = distance(z[:, SLOTS], t[:, SLOTS])
    S = SLOTS[23:46] if dyn else SLOTS[:23]
    H = distance(z[:, S], t[:, S])
    ds = [
        ("Base", B),
        ("Small", 0.88 * B + 0.12 * Z),
        ("Mix", 0.65 * B + 0.35 * Z),
        ("Large", 0.35 * B + 0.65 * Z),
        ("Band", 0.65 * B + 0.35 * H),
    ]
    if not dyn:
        W = [SLOTS[23 * j + k] for j in range(3) for k in range(15, 23)]
        T = distance(z[:, W], t[:, W])
        ds += [("Focus", 0.35 * B + 0.65 * H), ("Coh", 0.65 * B + 0.35 * T), ("Pure", Z)]
    out = {}
    for name, d in ds:
        out[name] = scores(d, n, y, g, 5, 0.35)
        if not dyn:
            out[name + "Reg"] = scores(d, n, y, g, 1, 0.1)
    return out


def branches(V, t, y, g, rot, pt):
    root = group(V, t, y, g)
    s = (y == 3) | (y == 4)
    d = y < 3
    rot, pt = modified(V, rot), modified(V, pt)
    stats = spec_bank(V[s], rot[s], t, y[s] - 3, g[s], False)
    p, a = [
        spec_bank(V[d], rep[d], t, y[d], g[d], True, bias)
        for rep, bias in [(pt, False), (rot, True)]
    ]
    q = weight(t, gatefit(V[d]))
    dyn = {k: (1 - q) * p[k] + q * a[k] for k in p}
    return root, stats, dyn


def fit(args):
    track, e, refresh = args
    path = state(track, e, "alt")
    if path.exists() and not refresh:
        return
    _, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    V = np.load(DATA / f"{track}_train_spec.npy")
    if e == "0":
        V = np.vstack((V, np.load(DATA / f"{track}_test_spec.npy")))
    idx = np.where(tr)[0]
    rot, pt = [np.load(DATA / f"{track}_{k}.npy")[idx] for k in ["augment", "pitch"]]
    root, s, d = branches(V[tr], V[va], y[tr], g[tr], rot, pt)
    out = {
        "rS561": root,
        **{"vS" + k: a for k, a in s.items()},
        **{"vD" + k: a for k, a in d.items()},
    }
    savepred(path, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
