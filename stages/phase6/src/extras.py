"""Single-window blocks for development. Any individual proposal uses at most 55 new values."""

import numpy as np
import sys
from micro import signal, rms, div, amplitudes, raw, normcov
from prepare import DATA
from numpy.lib.stride_tricks import sliding_window_view


def windows(x, k):
    return sliding_window_view(x, k, axis=1)[:, :: max(1, k // 3)].swapaxes(2, 3)


def energy(x, k):
    w = windows(x, k)
    return rms(w - w.mean(2, keepdims=True), 2)


def sumrow(x):
    return x.sum(axis=-1)


def dot(a, b):
    return div((a * b).sum((1, 2)), a.shape[1] * rms(a) * rms(b))


def col(*v):
    return np.column_stack(v)


def localstats(e, s):
    lo, mi, hi = np.quantile(e, [0.1, 0.5, 0.9], axis=1)
    return col(lo, mi, div(mi, s), div(hi, lo), div(e.std(1), e.mean(1)))


def pairs(e):
    x, y, z, t = e
    return [div(a, b) for a, b in [(z, t), (x, y), (z, x), (z, y), (t, x), (t, y)]]


def haar(z, k):
    c = np.concatenate((np.zeros_like(z[:, :1]), np.cumsum(z, 1)), 1)
    return (c[:, 2 * k :] - 2 * c[:, k:-k] + c[:, : -2 * k]) / k


def robust(z, k):
    q = windows(z, k)
    return rms(q - np.median(q, axis=2, keepdims=True), 2)


def quant(x):
    return np.quantile(x, [0.1, 0.5, 0.9], axis=1).T


def build(w):
    u, *xs = signal(w)
    av, ah, gv, gh = xs
    v = {}
    for k in [9, 15, 25, 50]:
        a = [energy(z, k) for z in xs]
        v["floor" + str(k)] = col(*(localstats(e, rms(z)) for e, z in zip(a, xs)))
        v["rel" + str(k)] = col(*(quant(e) for e in pairs(a)))
        v["calm" + str(k)] = col(*(np.quantile(e, [0.1, 0.25, 0.5], axis=1).T for e in a))
        v["spike" + str(k)] = col(
            *(div(e.max(1), e.mean(1)) for e in a),
            *(div(e.min(1), e.mean(1)) for e in a),
            *(div(e.mean(1), rms(z)) for e, z in zip(a, xs)),
        )
        order = np.argsort(a[3] * a[1], axis=1)
        sub = [np.take_along_axis(z, order[:, : max(1, z.shape[1] // 2)], 1).mean(1) for z in a]
        v["quiet" + str(k)] = col(*sub, *pairs(sub), *(div(s, rms(z)) for s, z in zip(sub, xs)))
    for b, name in [([1, 2, 5, 10, 20], "slow"), ([1, 2, 3, 4, 6], "rapid")]:
        branches = [[rms(haar(z, k)) for k in b] for z in xs]
        arr = [col(*r) for r in branches]
        v["h" + name] = col(*arr, *pairs(arr))
        v["d" + name] = col(*(div(a, rms(z)[:, None]) for a, z in zip(arr, xs)))
    # shape of the distribution of angular and linear innovations
    vals = []
    for k in [1, 5, 15]:
        for z in xs:
            a = z[:, k:] - z[:, :-k]
            n = np.linalg.norm(a, axis=2)
            vals.extend(
                (
                    np.quantile(n, 0.25, axis=1),
                    div(np.median(n, axis=1), rms(a)),
                    div(np.mean(n, axis=1), rms(z)),
                )
            )
    v["diff"] = col(*vals)
    # local spectral slope, roll-off and relative spinning
    for tag, edges in [
        ("below", [1, 2, 4, 7, 12, 19]),
        ("above", [9, 15, 22, 32, 46, 61, 76]),
        ("all", [1, 3, 6, 12, 20, 33, 50, 76]),
    ]:
        p = [amplitudes(z) for z in xs]
        levels = [col(*(np.sqrt(r[:, i:j].sum(1)) for i, j in zip(edges, edges[1:]))) for r in p]
        v["mag" + tag] = col(*levels)
        v["ratio" + tag] = col(*pairs(levels))
        v["shape" + tag] = col(*(div(r[:, 1:], r[:, :-1]) for r in levels))
    # Mechanics of tilt and body rotation versus linear acceleration.
    q = []
    comp = []
    sv = []
    for k in (1, 3, 6, 12):
        a = haar(ah, k)
        b = np.cross(u, haar(gh, k))
        raw_a = ah[:, k : -k + 1 or None]
        raw_b = np.cross(u, gh[:, k : -k + 1 or None])
        for x, y in [(a, b), (a, raw_b), (raw_a, b)]:
            q.extend((dot(x, y), dot(x, np.cross(u, y)), div(rms(x), rms(y))))
        for x, y in [(a, b), (raw_a, b)]:
            comp.extend((div(rms(x - y), rms(y)), div(rms(x + y), rms(y))))
        for x, y in [(haar(w[:, :, :3], k), haar(w[:, :, 3:], k)), (a, b)]:
            sv.append(np.linalg.svd(normcov(x, y), compute_uv=False)[:, :2])
    v["mech"] = col(*q)
    v["torsion"] = col(*comp, *sv)
    # Cross-sectional, gravity-referenced shape information
    ps = []
    ls = []
    for k in [1, 4, 12, 25]:
        S = [haar(z, k) for z in xs]
        va, ha, vg, hg = S
        for vert, hor in [(va, ha), (vg, hg), (va, hg), (vg, ha)]:
            ps.append(np.linalg.norm(normcov(vert, hor), axis=2))
        ps.append(dot(va, vg))
        ps.extend([dot(ha, hg), dot(ha, np.cross(u, hg))])
        for hor in (ha, hg):
            vals = np.linalg.eigvalsh(normcov(hor, hor))
            ls.append(vals[:, 2])
    v["align"] = col(*ps, *ls)
    assert all(len(z) == len(w) and z.shape[1] <= 55 and np.isfinite(z).all() for z in v.values())
    return v


def make(t, s):
    w = raw(t, s)
    a = [build(w[i : i + 180]) for i in range(0, len(w), 180)]
    np.savez(DATA / f"{t}_{s}_extra.npz", **{k: np.vstack([b[k] for b in a]) for k in a[0]})
    print(t, s, len(w), len(a[0]), flush=True)


if __name__ == "__main__":
    for t in ["raw3", "bridge"]:
        make(t, sys.argv[1])
