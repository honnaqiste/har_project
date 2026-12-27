"""Reusable kernel estimator. Only 561-column training vectors and train-only transformed copies."""

import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from core import balance, sq, stable, Rank, gatefit, weight
from spectrum import SLOTS, recover
from alternate import LEFT, posture
from primary import motion
from micro import PLACE, restore
from paths import SPARE, unpack


def fit_view(x, tag, model, style=None):
    f = Rank().fit(x)
    model[tag + "R"] = f.sorted
    z = f.transform(x)
    if style is not None:
        w = stable(z, *style)
        model[tag + "w"] = w
        z *= w
    return np.ascontiguousarray(z, dtype="f")


def view(x, tag, model):
    f = Rank()
    f.sorted = model[tag + "R"]
    z = f.transform(x)
    if tag + "w" in model:
        z *= model[tag + "w"]
    return np.ascontiguousarray(z, dtype="f")


def support(dist, y, weight, c, gamma, k, params, tag):
    gram = np.asarray(np.exp(-gamma * dist), order="C", dtype="d")
    coefs = []
    bias = []
    for j in range(k):
        obj = SVC(C=c, kernel="precomputed", cache_size=120).fit(gram, y == j, sample_weight=weight)
        a = np.zeros(len(y))
        a[obj.support_] = obj.dual_coef_[0]
        coefs.append(a)
        bias.append(obj.intercept_[0])
    u = np.stack(coefs, axis=1)
    i = (u != 0).any(1)
    params[tag + "a"] = u[i]
    params[tag + "b"] = np.array(bias)
    return i


def distance(a, b):
    return sq(a, b) / a.shape[1]


def score(d, model, tag, gamma):
    return np.exp(-gamma * d) @ model[tag + "a"] + model[tag + "b"]


def dyn_metric(d0, d1, d2):
    return 0.96 * (0.65 * d0 + 0.35 * d1) + 0.04 * d2


def dynamic_fit(c, extra):
    idx = np.flatnonzero(c.tr)
    z = c.s[idx]
    g, y = c.g[idx], c.y[idx]
    r = Rank().fit(z[:, LEFT])
    x = r.transform(z[:, LEFT])
    clf = SVC(C=5, gamma=0.35 / x.shape[1]).fit(x, y < 3, sample_weight=balance(y, g))
    model = dict(
        rank=r.sorted,
        route=x[clf.support_],
        coef=clf.dual_coef_[0],
        bias=clf.intercept_,
        gate=np.asarray(gatefit(z[y < 3])),
    )
    for key in ["pitch", "rot"]:
        a, i, y, g = motion(c, key)
        u = fit_view(recover(a), key + "o", model, (y, g) if key == "rot" else None)
        b = fit_view(a[:, SLOTS], key + "s", model)
        d = fit_view(extra[i], key + "d", model)
        gram = dyn_metric(distance(u, u), distance(b, b), distance(d, d))
        sel = support(gram, y, balance(y, g), 5, 0.35, 3, model, key)
        del gram
        for j, v in zip("osd", [u, b, d]):
            model[key + j + "x"] = v[sel]
    return model


def dynamic_predict(s, x, model):
    r = Rank()
    r.sorted = model["rank"]
    a = r.transform(s[:, LEFT])
    h = np.exp(-0.35 * distance(a, model["route"])) @ model["coef"] + model["bias"]
    group = posture(s, (h > 0).astype(float))
    val = []
    for key in ["pitch", "rot"]:
        d = dyn_metric(
            *(
                distance(view(a, key + j, model), model[key + j + "x"])
                for j, a in zip("osd", [recover(s), s[:, SLOTS], x])
            )
        )
        val.append(softmax(2 * score(d, model, key, 0.35), axis=1))
    j, m, lo, hi = model["gate"]
    w = weight(s, (int(j), m, lo, hi))
    group[:, :3] = group[:, :3].sum(1)[:, None] * ((1 - w) * val[0] + w * val[1])
    return group
