"""Second round, exploratory. Reconstruct covariance from 3 std + 3 Pearson entries.
The interface takes exactly the original 561 values and no other information.
"""

import time
import numpy as np
from data import NODES, run, matrix, masks, savepred, state
from models import Rank, balance, kernel


def div(a, b):
    return a / np.maximum(b, 1.0e-14)


def geometry(x):
    assert x.ndim == 2 and x.shape[1] == 561
    u = x[:, 40:43]
    u = div(u, np.linalg.norm(u, axis=1, keepdims=True))
    out = []
    for first in (0, 40, 80, 120, 160):
        a = x[:, first : first + 40]
        sd = a[:, 3:6]
        c = np.zeros((len(x), 3, 3))
        for j in range(3):
            c[:, j, j] = sd[:, j] ** 2
        for k, (j, bidx) in enumerate([(0, 1), (0, 2), (1, 2)]):
            c[:, j, bidx] = c[:, bidx, j] = sd[:, j] * sd[:, bidx] * a[:, 37 + k]
        v = np.maximum(0, np.einsum("bi,bij,bj->b", u, c, u))
        full = (sd * sd).sum(1)
        h = np.maximum(full - v, 0)
        ev = np.maximum(0, np.linalg.eigvalsh(c))
        corr = np.linalg.norm(np.einsum("bij,bj->bi", c, u) - u * v[:, None], axis=1)
        out.extend(
            [
                v,
                h,
                full,
                div(v, full),
                div(corr, np.sqrt(v * h)),
                div(ev[:, 0], full),
                div(ev[:, 1], full),
                div(ev[:, 2], full),
                ev,
            ]
        )
    for start in (302, 381, 460):
        energy = x[:, start : start + 42].reshape(-1, 3, 14).sum(1)[:, :8]
        out.extend([energy, div(energy, energy.sum(1, keepdims=True))])
    inv = np.column_stack([*out, x[:, 200:213], x[:, 226:265], x[:, 502:554]])
    # angular-to-linear vibration ratios and time-domain frequency proxies.
    more = []
    for start in (0, 40, 80, 120, 160):
        z = x[:, start : start + 40]
        spread = z[:, 3:6]
        more.extend(
            [
                div(spread, np.linalg.norm(spread, axis=1, keepdims=True)),
                div(z[:, 6:9], spread),
                div(z[:, 19:22], spread),
                div(z[:, 9:12] - z[:, 12:15], spread),
            ]
        )
    for i, j in [(0, 120), (120, 160), (0, 80), (40, 120), (80, 160), (40, 0)]:
        a, b = x[:, i + 3 : i + 6], x[:, j + 3 : j + 6]
        more.extend(
            [
                div(a, b),
                div(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)),
                div(a[:, :, None], b[:, None, :]).reshape(-1, 9),
            ]
        )
    return inv, np.column_stack(more)


def standard(x, t):
    m = Rank().fit(x)
    return m.transform(x), m.transform(t)


def suppress(x, t, y, g, scale):
    # Regularize the kernel against variations of class-conditional subject centroids.
    mu = np.array([[x[(y == c) & (g == u)].mean(0) for u in np.unique(g)] for c in np.unique(y)])
    a = (mu - mu.mean(1, keepdims=True)).reshape(-1, x.shape[1])
    _, s, v = np.linalg.svd(a / np.sqrt(len(a)), full_matrices=False)
    w = 1 - 1 / np.sqrt(1 + scale * s**2)

    def transform(q):
        return q - ((q @ v.T) * w) @ v

    return transform(x), transform(t)


def views(x, t, y, g):
    a, b = standard(x, t)
    inv, rat = geometry(x)
    invt, ratt = geometry(t)
    i, j = standard(inv, invt)
    r, s = standard(rat, ratt)

    def blocks(*pairs):
        size = sum(p[0].shape[1] for p in pairs)
        return [
            np.hstack([p[k] * np.sqrt(size / p[0].shape[1] * p[2]) for p in pairs]) for k in (0, 1)
        ]

    out = {}
    w = balance(y, g)

    def add(tag, m, n, c=5, gm=0.35):
        out[tag] = kernel(m, n, y, c, gm, w)

    add("Invariant", i, j)
    add("Ratios", r, s)
    add("Gravity", *blocks((a, b, 0.4), (i, j, 0.6)))
    add("Shapes", *blocks((a, b, 0.45), (r, s, 0.55)))
    add("Cov", *blocks((a, b, 0.3), (i, j, 0.5), (r, s, 0.2)))
    add("Moderate", *suppress(a, b, y, g, 0.3))
    add("Strong", *suppress(a, b, y, g, 3))
    add("Linear", a, b, 2, 0.05)
    add("Tight", a, b, 2, 0.95)
    if len(np.unique(y)) == 2:
        # Separate quasi-static inclination and gyro fine motion. Inference never sees a subject ID.
        ang = np.r_[40:43, 49:55, 56:59, 213, 216:220, 558:561]
        gyro = np.r_[120:200, 239:265, 423:502, 528:554]
        noangle = np.setdiff1d(np.arange(561), ang)
        add("Tilt", a[:, ang], b[:, ang])
        add("Gyro", a[:, gyro], b[:, gyro])
        add("Motion", a[:, noangle], b[:, noangle])
        add("Sway", *blocks((a, b, 0.40), (a[:, gyro], b[:, gyro], 0.35), (r, s, 0.25)))
    else:
        mag = np.r_[200:213, 226:265, 502:554]
        add("Tilt", a[:, 40:43], b[:, 40:43])
        add("Gyro", a[:, mag], b[:, mag])
        noangle = np.r_[0:40, 80:213, 226:558]
        add("Motion", a[:, noangle], b[:, noangle])
        add("Sway", *blocks((a, b, 0.15), (i, j, 0.85)))
    return out


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "phys")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = time.perf_counter()
    out = {}
    for node, s in NODES.items():
        train = tr & (y >= s.start) & (y < s.stop)
        z = views(X[train], X[va], y[train] - s.start, g[train])
        out.update({node + k: p for k, p in z.items()})
    savepred(dest, va, out)
    print(track, e, tr.sum(), va.sum(), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
