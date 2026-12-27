"""Independent six-way SVM controls for a column-replacement ablation."""

from time import perf_counter
import numpy as np
from core import geometry, standard, mix
from data import DATA, matrix, masks, run, state, savepred
from spectrum import SLOTS, recover
from alternate import modified
from mkl import predict_gram


def flat(u, v, y, g, c=5, gamma=0.35):
    # Same distance convention as FlatAlign, using blocks to cap peak memory.
    a = np.ascontiguousarray(np.vstack((u, v)), dtype=np.float32) / np.sqrt(np.float32(u.shape[1]))
    K = np.empty((len(a), len(u)), dtype="f" if len(u) > 12000 else "d")
    norms = (a * a).sum(1)
    for j in range(0, len(a), 256):
        s = slice(j, j + 256)
        d = norms[s, None] + norms[None, : len(u)] - 2 * a[s] @ a[: len(u)].T
        K[s] = np.exp(-gamma * np.maximum(d, 0))
    return predict_gram(K[: len(u)], K[len(u) :], y, g, c)


def fit(args):
    track, e, refresh = args
    path = state(track, e, "plain")
    if path.exists() and not refresh:
        return
    _, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    v = np.load(DATA / f"{track}_train_spec.npy")
    if e == "0":
        v = np.vstack((v, np.load(DATA / f"{track}_test_spec.npy")))
    idx = np.flatnonzero(tr)
    r = modified(v[tr], np.load(DATA / f"{track}_augment.npy")[idx])
    z, t = np.vstack([v[tr], r]), v[va]
    yy, gg = np.tile(y[tr], 2), np.tile(g[tr], 2)
    out = {"VFlat": flat(*standard(z, t), yy, gg)}
    print(track, e, "VFlat", round(perf_counter() - start, 2), flush=True)
    x, q = recover(z), recover(t)
    a, b = standard(x, q)
    u, proj_test = standard(geometry(x)[0], geometry(q)[0])
    h, j = standard(z[:, SLOTS], t[:, SLOTS])

    def design(a, u, h):
        base = mix(a, u)
        return np.column_stack(
            (
                base * np.sqrt(0.65 * (base.shape[1] + 69) / base.shape[1]),
                h * np.sqrt(0.35 * (base.shape[1] + 69) / 69),
            )
        )

    out["VFlatMix"] = flat(design(a, u, h), design(b, proj_test, j), yy, gg)
    savepred(path, va, out)
    print(track, e, "VFlatMix", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
