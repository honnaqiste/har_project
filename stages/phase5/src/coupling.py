"""Frequency-amplitude and directional proxies computed solely from phase-four columns."""

import numpy as np
from time import perf_counter
from core import div, stable, geometry, standard, sq, weight, gatefit
from data import DATA, matrix, masks, state, savepred, run
from metric import distance, variance
from regular import scores


def moments(x):
    # All three axes; excess jerk divided by acceleration reflects spectral location.
    bands = np.stack(
        [x[:, j : j + 42].reshape(len(x), 3, 14)[:, :, :8] for j in (302, 381, 460)], axis=1
    )
    b = bands.sum(axis=2)
    norm = div(b, b.sum(2, keepdims=True))
    # Ratios across sensors and between the first and following bands
    v = [norm.reshape(len(x), -1), b.reshape(len(x), -1)]
    for i, j in [(1, 0), (2, 0), (2, 1)]:
        v += [div(b[:, i], b[:, j]), div(norm[:, i], norm[:, j])]
    v = np.column_stack(v)
    h = []
    for q in [bands[:, :, :, 0], bands[:, :, :, 1:3].sum(3), bands[:, :, :, 3:].sum(3)]:
        vv = q[:, :, 0]
        hh = q[:, :, 1:].sum(2)
        for i in range(3):
            h.extend((vv[:, i], hh[:, i], div(vv[:, i], hh[:, i])))
        for i, j in [(1, 0), (2, 0), (2, 1)]:
            h.extend([div(m[:, i], n[:, j]) for m in (vv, hh) for n in (vv, hh)])
    w = variance(x)
    phys = []
    for q in (w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]):
        phys.extend((q, div(q[:, 0], q[:, 1])))
    for i, j in [(3, 0), (3, 4), (3, 1), (0, 2), (4, 2), (0, 1)]:
        phys.append(div(w[:, i, :2, None], w[:, j, None, :2]).reshape(len(x), -1))
    # Low to high frequency variation in the short axis and the transverse plane
    for i, j in [(0, 2), (3, 4)]:
        phys.append(div(div(w[:, i, 0], w[:, j, 0]), div(w[:, i, 1], w[:, j, 1])))
    rate = []
    for i in (265, 344, 423):
        z = x[:, i : i + 37]
        rate.extend(
            [
                z[:, 25:31],
                div(z[:, 9:12], z[:, :3]),
                div(z[:, 3:6], z[:, :3]),
                div(z[:, 6:9], z[:, :3]),
            ]
        )
    for i in (502, 515, 528, 541):
        rate.extend([x[:, i + 9 : i + 11], div(x[:, i + 3], x[:, i])])
    return {
        "Power": v,
        "VH": np.column_stack(h),
        "Spin": np.column_stack(phys),
        "Rate": np.column_stack(rate),
    }


def bank(x, t, y, g, dyn, bias, extended=True):
    n = len(x)
    if dyn:
        a, b = standard(x, t)
        if bias:
            h = stable(a, y, g)
            a, b = a * h, b * h
        mat = np.vstack((a, b)).astype("f")
        B = sq(mat, mat[:n]) / mat.shape[1]
    else:
        B = 0.4 * distance(x, t) + 0.6 * distance(geometry(x)[0], geometry(t)[0])
    u, v = moments(x), moments(t)
    out = {}
    joint = np.zeros_like(B)
    for k in [*u, "Joint"]:
        D = joint if k == "Joint" else distance(u[k], v[k])
        if k != "Joint":
            joint += D / len(u)
        for j in [20, 50] if not dyn else [25]:
            d = B * (1 - j / 100) + D * j / 100
            out[k + str(j)] = scores(d, n, y, g, 5, 0.35)
            if not dyn:
                out[k + str(j) + "R"] = scores(d, n, y, g, 1, 0.1)
    return out


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "pro")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = perf_counter()
    rot, pt = [np.load(DATA / f"{track}_{k}.npy") for k in ["augment", "pitch"]]
    i = np.flatnonzero(tr & (y >= 3) & (y < 5))
    s = bank(np.vstack((X[i], rot[i])), X[va], np.tile(y[i] - 3, 2), np.tile(g[i], 2), False, False)
    i = np.flatnonzero(tr & (y < 3))
    q = weight(X[va], gatefit(X[i]))
    p, a = [
        bank(np.vstack((X[i], rep[i])), X[va], np.tile(y[i], 2), np.tile(g[i], 2), True, bias)
        for rep, bias in [(pt, False), (rot, True)]
    ]
    out = {"s" + k: v for k, v in s.items()}
    for k in p:
        out["d" + k] = p[k] * (1 - q) + a[k] * q
    savepred(dest, va, out)
    print(track, e, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
