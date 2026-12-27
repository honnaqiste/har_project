"""Post-primary kernel bank. Every view is a function of one 561-vector."""

from time import perf_counter
import numpy as np
from core import geometry, standard, sq, div
from mkl import predict_gram
from data import DATA, matrix, masks, run, state, savepred


def variance(x):
    u = x[:, 40:43]
    u = div(u, np.linalg.norm(u, axis=1, keepdims=True))
    stats = []
    for j in (0, 40, 80, 120, 160):
        z = x[:, j : j + 40]
        sd = z[:, 3:6]
        C = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
        for k, (i, h) in enumerate([(0, 1), (0, 2), (1, 2)]):
            C[:, i, h] = C[:, h, i] = z[:, 37 + k]
        C = C * sd[:, :, None] * sd[:, None, :]
        v = np.maximum(0, np.einsum("bi,bij,bj->b", u, C, u))
        total = (sd**2).sum(1)
        h = np.maximum(0, total - v)
        stats.append(np.column_stack((v, h, total)))
    return np.sqrt(np.stack(stats, axis=1))


def axes(x):
    z = variance(x)
    gyro = z[:, 3, 0]
    # Angular velocity around gravity divided by horizontal angular velocity,
    # acceleration and angular jerk. The ratios cancel amplitude units within a sensor.
    ratios = [div(gyro[:, None], z[:, i]) for i in [0, 1, 2, 3, 4]]
    core = np.column_stack((z[:, 3, :], *ratios))
    spec = []
    for i, j in [(3, 0), (3, 4), (3, 1), (4, 2), (0, 2), (0, 1)]:
        spec.append(div(z[:, i, :, None], z[:, j, None, :]).reshape(len(z), -1))
    for i in [0, 1, 2, 3, 4]:
        spec.extend([z[:, i], div(z[:, i, 0], z[:, i, 2])])
    return core, np.column_stack(spec)


def distance(z, t):
    a, b = standard(z, t)
    x = np.vstack((a, b)).astype("f")
    return sq(x, x[: len(z)]) / a.shape[1]


def bank(x, t, y, g):
    n = len(x)
    projection = distance(geometry(x)[0], geometry(t)[0])
    A = distance(x, t)
    B = A * 0.4 + projection * 0.6
    u, v = axes(x)
    p, q = axes(t)
    Y = distance(u, p)
    Z = distance(v, q)
    out = {}

    def add(tag, D, c=5, b=0.35):
        K = np.exp(-b * D)
        out["s" + tag] = predict_gram(K[:n], K[n:], y, g, c)

    for c, b in [
        (1, 0.1),
        (2, 0.35),
        (20, 0.35),
        (5, 0.12),
        (5, 0.8),
        (5, 1.6),
        (20, 0.1),
        (20, 0.8),
    ]:
        add(f"R{c}g{int(b * 100)}", B, c, b)
    for i in (20, 80, 95):
        add("I" + str(i), (1 - i / 100) * A + i / 100 * projection)
    add("Lap", np.sqrt(B), 10, 0.55)
    add("Cauchy", np.log1p(0.5 * B), 5, 1.0)
    add("Separable", -np.log(0.4 * np.exp(-0.35 * A) + 0.6 * np.exp(-0.35 * projection)), 5, 1)
    for k, d in [("Yaw", Y), ("Ratio", Z)]:
        for w in (10, 30, 60):
            add(k + str(w), B * (1 - w / 100) + d * w / 100)
    return out


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "static")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    idx = np.flatnonzero(tr & (y >= 3) & (y < 5))
    start = perf_counter()
    z = np.vstack((X[idx], np.load(DATA / f"{track}_augment.npy")[idx]))
    out = bank(z, X[va], np.tile(y[idx] - 3, 2), np.tile(g[idx], 2))
    savepred(dest, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
