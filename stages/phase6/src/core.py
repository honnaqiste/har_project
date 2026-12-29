"""Rank, kernel and sensor maps shared with the archived phase-four experiment."""

import numpy as np
from scipy.special import ndtri, softmax
from sklearn.svm import SVC
from data import NODES


class Rank:
    """Empirical CDF of each column, averaging exact ties before Gaussian transform."""

    def fit(self, x):
        self.sorted = np.sort(x.T, axis=1)
        return self

    def transform(self, x):
        z = np.empty_like(x, dtype=float)
        for j, s in enumerate(self.sorted):
            a = np.ascontiguousarray(x[:, j])
            z[:, j] = (np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right")) / (
                2 * len(s)
            )
        return ndtri(np.clip(z, 0.003, 0.997))


def balance(y, g):
    tag = 10 * g + y
    return len(y) / (np.bincount(tag)[tag] * len(np.unique(tag)))


def stable(x, y, g):
    # A diagonal metric uses both between-class separation and same-class subject drift.
    mu = np.array([[x[(g == u) & (y == c)].mean(0) for c in np.unique(y)] for u in np.unique(g)])
    v = mu.var(0).mean(0)
    b = mu.mean(0).var(0)
    w = (b + 0.014) / (v + 0.06)
    w = np.minimum(w, 10 * w.mean())
    return np.sqrt(w / w.mean())


def sq(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * (a @ b.T)
    return np.maximum(d, 0)


def kernel(x, t, y, c=5, gamma=0.45, weights=None):
    # One-vs-rest margins share the same Gram matrix.
    k = np.exp((-gamma / x.shape[1]) * sq(x, x))
    kt = np.exp((-gamma / x.shape[1]) * sq(t, x))
    n = len(np.unique(y))
    s = np.array(
        [
            SVC(C=c, kernel="precomputed", cache_size=150, tol=0.001)
            .fit(k, y == i, sample_weight=weights)
            .decision_function(kt)
            for i in range(n if n > 2 else 1)
        ]
    ).T
    return softmax(2 * (s if n > 2 else np.column_stack([s, -s])), axis=1)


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


def mix(a, b):
    n = a.shape[1] + b.shape[1]
    return np.column_stack([a * np.sqrt(0.4 * n / a.shape[1]), b * np.sqrt(0.6 * n / b.shape[1])])


def gatefit(x, col=40, q=0.9):
    center = np.median(x[:, col])
    lo, hi = np.quantile(abs(x[:, col] - center), [q - 0.2, q])
    return col, center, lo, hi


def weight(x, spec):
    col, center, lo, hi = spec
    return np.clip((abs(x[:, col] - center) - lo) / max(hi - lo, 1e-12), 0, 1)[:, None]


def combine(root, dp, sp):
    p = root.astype(float).copy()
    for s, b in zip(NODES.values(), [dp, sp]):
        if b is not None:
            p[:, s] = p[:, s].sum(1, keepdims=True) * b
    assert np.allclose(p.sum(1), 1)
    return p
