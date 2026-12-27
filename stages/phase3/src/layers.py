"""OOF learners and policies. Eval labels and IDs are never inference arguments."""

from base import (
    COMBOS,
    MODELS,
    FOLDS,
    raw_scores,
    LogisticRegression,
    make_pipeline,
    StandardScaler,
)
from measures import nll, entropy, mean_f1
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax, logit
from sklearn.isotonic import IsotonicRegression


def norm(q, default):
    s = q.sum(1, keepdims=True)
    return np.divide(q, s, out=default.copy(), where=s > 0)


def votes(h):
    return np.eye(6, dtype=int)[h].sum(1)


def majority(h):
    v = votes(h)
    return np.where(v.max(1) >= 3, v.argmax(1), h[:, 0])


def pool(p, c):
    return p[:, c, :].mean(1)


def key(c):
    return "+".join(MODELS[i] for i in c)


def choose(p, y, g):
    vals = [mean_f1(y, pool(p, c).argmax(1), g) for c in COMBOS]
    return COMBOS[np.argmax(np.round(vals, 12))], vals


def weights(p, y):
    q = p[np.arange(len(y)), :, y]

    def obj(w):
        return -np.log(np.maximum(q @ w, 1e-15)).mean()

    opt = minimize(
        obj,
        np.ones(5) / 5,
        method="SLSQP",
        bounds=[(0, 1)] * 5,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-11, "maxiter": 500},
    )
    assert opt.success, opt.message
    return opt.x / opt.x.sum()


def temp(q, t):
    return softmax(np.log(np.clip(q, 1e-15, 1)) / t, axis=1)


def calibrate(a, y, b):
    opt = minimize_scalar(lambda t: nll(y, temp(a, t)), method="bounded", bounds=(0.05, 10))
    assert opt.success
    sig = np.empty_like(b)
    iso = sig.copy()

    def z(x):
        return logit(np.clip(x, 1e-7, 1 - 1e-7))[:, None]

    for j in range(6):
        lab = (y == j).astype(int)
        sig[:, j] = (
            LogisticRegression(C=1, max_iter=1000)
            .fit(z(a[:, j]), lab)
            .predict_proba(z(b[:, j]))[:, 1]
        )
        iso[:, j] = IsotonicRegression(out_of_bounds="clip").fit(a[:, j], lab).predict(b[:, j])
    return {"Soft": b, "Temp": temp(b, opt.x), "Sigmoid": norm(sig, b), "Iso": norm(iso, b)}, float(
        opt.x
    )


def signals(p, h):
    q = p.mean(1)
    two = np.sort(q)[:, -2:]
    e = entropy(q)
    v = votes(h)
    return dict(
        Max=1 - two[:, 1],
        Gap=1 - (two[:, 1] - two[:, 0]),
        Entropy=e / np.log(6),
        Vote=1 - v.max(1) / 5,
        JS=(e - entropy(p).mean(1)) / np.log(5),
        SVMgap=1 - np.diff(np.sort(p[:, 0])[:, -2:], axis=1).ravel(),
    )


def design(p, h):
    q = p.mean(1)
    pred = q.argmax(1)
    support = p[np.arange(len(p)), :, pred]
    return np.column_stack(
        [*signals(p, h).values(), support, (h == pred[:, None]).astype(float), np.eye(6)[pred]]
    )


def detector(p, h, y):
    X = design(p, h)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)).fit(
        X, y != p.mean(1).argmax(1)
    )


def alert(d, p, h):
    return d.predict_proba(design(p, h))[:, 1]


def cross_alert(track, ex, y, f, idx):
    # For each inner holdout re-create OOF fitting predictions on *other* inner folds only.
    pred = np.full(len(f), np.nan)
    for v in FOLDS:
        if v in ex:
            continue
        inner = ex + (v,)
        a, b, tr = raw_scores(track, f, inner, True)
        d = detector(a, b, y[tr])
        p, h, va = raw_scores(track, f, inner)
        sel = f[va] == v
        pred[f == v] = alert(d, p[sel], h[sel])
    assert np.array_equal(np.isfinite(pred), idx)
    return pred[idx]


def cut(x, c):
    k = int(np.ceil(c * len(x))) - 1
    return np.partition(x, k)[k]


def limits(x, h, kind, c):
    # Conservative with ties: accept the entire boundary group.
    default = cut(x, c)
    if kind == "ByClass":
        return np.array([cut(x[h == j], c) if (h == j).any() else default for j in range(6)])
    return np.full(6, default)


def fit(track, ex, y, f, g):
    p, h, tr = raw_scores(track, f, ex, True)
    a, b, va = raw_scores(track, f, ex)
    assert not set(g[va]) & set(g[tr])
    truth = y[tr]
    q = p.mean(1)
    r = a.mean(1)
    c, vals = choose(p, truth, g[tr])
    w = weights(p, truth)
    stack = LogisticRegression(C=1, max_iter=1000).fit(p.reshape(len(p), -1), truth)
    out = {k: b[:, i] for i, k in enumerate(MODELS)}
    out.update(
        Hard=majority(b),
        Soft=r.argmax(1),
        Weighted=(a * w[None, :, None]).sum(1).argmax(1),
        Stack=stack.predict(a.reshape(len(a), -1)),
        Chosen=pool(a, c).argmax(1),
    )
    probs, T = calibrate(q, truth, r)
    ins = signals(p, h)
    scores = signals(a, b)
    ins["Learned"] = cross_alert(track, ex, y, f, tr)
    d = detector(p, h, truth)
    scores["Learned"] = alert(d, a, b)
    gates = {}
    params = []
    for meth in ["Gap", "Vote", "Learned", "ByClass", "Max", "Entropy", "JS", "SVMgap"]:
        var = "Gap" if meth == "ByClass" else meth
        for level in (80, 90, 95):
            lim = limits(ins[var], q.argmax(1), meth, level / 100)
            gates[f"{meth}_{level}"] = scores[var] <= lim[out["Soft"]]
            params.append(
                dict(method=meth, target=level, **{f"c{i + 1}": z for i, z in enumerate(lim)})
            )
    assert all(np.isfinite(x).all() for x in [*probs.values(), *scores.values()])
    pars = dict(chosen=key(c), temperature=T, **dict(zip(MODELS, w)))
    return va, a, b, out, probs, scores, gates, pars, params, vals
