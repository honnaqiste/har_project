"""Static experts. Train-only grouping. Every scorer in one bank consumes the same feature vector."""

import numpy as np
from core import balance
from fit7 import fit_view, view, distance, support, score
from primary import base_static
from micro import PLACE
from resample import features
from tune import PROFILES

PARAMS = {"Far": (0.5, 4, 0.12, 0.16, -1)}


def weighting(c, mode):
    y, g = c.labels()
    w = balance(y, g)
    if not mode:
        return w
    # Angular separation of robust class centers. Closer poses get priority in Near.
    a = c.s[c.train, 40:43]
    a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    val = []
    for u in np.unique(g):
        group = c.G == u
        v = [np.median(a[group & (c.Y == j)], axis=0) for j in (0, 1)]
        val.append(np.linalg.norm(v[0] - v[1]))
    val = np.array(val)
    other = (np.median(val) - val) / (np.std(val) + 1e-12)
    mult = np.exp(0.55 * mode * np.clip(other, -2, 2))
    w *= mult[np.searchsorted(np.unique(g), g)]
    return w / w.mean()


def base_fit(c, store):
    x, _ = base_static(c)
    ds = [0, 0]
    for i, v in enumerate(x[:6]):
        tag = f"d{i}"
        z = fit_view(v, tag, store)
        store[tag + "x"] = z
        d = distance(z, z)
        for j, p in enumerate(["Quiet", "Split"]):
            ds[j] += PROFILES[p][i] * d
    return ds


def metric(ds, d, k):
    u, _, _, r, _ = PARAMS[k]
    b = ds[0] if u == 1 else ds[1] if u == 0 else u * ds[0] + (1 - u) * ds[1]
    if r == 0:
        return b
    return (1 - r) * b + r * d


def angular_fit(c, ds, x, keys):
    p = {}
    y, g = c.labels()
    weights = {u: weighting(c, u) for u in set(PARAMS[k][-1] for k in keys)}
    a = fit_view(np.tile(x[c.train], (2, 1)), "e", p)
    p["ex"] = a
    d = distance(a, a)
    for k in keys:
        _, cost, gamma, _, mode = PARAMS[k]
        sel = support(metric(ds, d, k), y, weights[mode], cost, gamma, 1, p, k)
        p[k + "i"] = np.flatnonzero(sel)
    return p


def base_dist(v, s, model):
    ds = [0, 0]
    for i, a in enumerate(features(s, v[:, PLACE])[:6]):
        tag = f"d{i}"
        d = distance(view(a, tag, model), model[tag + "x"])
        for j, p in enumerate(["Quiet", "Split"]):
            ds[j] += PROFILES[p][i] * d
    return ds


def margins(ds, x, model, keys):
    d = distance(view(x, "e", model), model["ex"])
    return {
        k: score(metric(ds, d, k)[:, model[k + "i"]], model, k, PARAMS[k][2])[:, 0] for k in keys
    }
