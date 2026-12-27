"""Train-subject robustness, subject-disjoint hard mining, supervised metric, conditional gate."""

import numpy as np
from scipy.special import softmax, expit, logsumexp
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from data import run, state
from system6 import Context, write, signed, svm
from core import balance, standard, sq, stable
from micro import PLACE
from time import perf_counter

GATES = ["Rebuilt", "A", "B", "C", "ABC"]


def inner_margins(c):
    # Each training subject is scored by a fold leaving that subject's group out
    # in addition to all validation groups (including BOTH outer+inner when nested).
    m = np.empty((len(c.train), len(GATES)))
    counts = np.zeros(len(m))
    for j in np.unique(c.F):
        key = "".join(sorted(("" if c.review else c.e) + str(j)))
        with np.load(state(c.t, key, "first")) as bank:
            ids = bank["index"]
            b = c.F == j
            a = np.searchsorted(ids, c.train[b])
            assert np.array_equal(ids[a], c.train[b])
            m[b] = np.column_stack([bank[k][a] for k in GATES])
            counts[b] += 1
    assert (counts == 1).all()
    with np.load(state(c.t, c.e, "first")) as bank:
        assert np.array_equal(c.test, bank["index"])
        q = np.column_stack([bank[k] for k in GATES])
    return m, q


def weight_gate(m, q, y, g):
    # Convex mixture of expert margins with a tiny, regularized softmax gate
    def inp(a):
        return np.column_stack([np.ones(len(a)), np.abs(a), np.ptp(a, 1), np.std(a, 1)])

    s = inp(m)

    def cost(z):
        v = z.reshape(s.shape[1], m.shape[1])
        h = softmax(s @ v, axis=1)
        margin = (h * m).sum(1)
        b = -signed(y) * 4
        w = balance(y, g)
        a = w * expit(b * margin) * b
        reg = 5.0
        grad = s.T @ (h * (m - margin[:, None]) * a[:, None]) + reg * v
        return w @ np.logaddexp(0, b * margin) + 0.5 * reg * (z @ z), grad.ravel()

    opt = minimize(cost, np.zeros(s.shape[1] * m.shape[1]), jac=True, method="L-BFGS-B")
    assert opt.success
    return (q * softmax(inp(q) @ opt.x.reshape(s.shape[1], -1), axis=1)).sum(1)


def logistic(X, T, y, g, rate, pair=0):
    # Regularized log-mean-exp group risk or within-subject ranking loss.
    b = signed(y)
    _, index = np.unique(g, return_inverse=True)
    n = len(np.unique(g))
    w = balance(y, g) * n / len(y)
    p = []
    q = []
    if pair:
        r = np.random.default_rng(623)
        for j in np.unique(g):
            for t, lab in [(p, 0), (q, 1)]:
                t.extend(r.choice(np.flatnonzero((g == j) & (y == lab)), 512))
        p, q = np.asarray(p), np.asarray(q)

    def loss(u):
        h = (X @ u[:-1]) + u[-1]
        d = -h * b
        ell = np.bincount(index, weights=w * np.logaddexp(0, d))
        if rate:
            risk = (logsumexp(rate * ell) - np.log(n)) / rate
            prob = softmax(rate * ell)
        else:
            risk = ell.mean()
            prob = np.ones(n) / n
        grad = -b * expit(d) * w * prob[index]
        if pair:
            dv = h[q] - h[p]
            risk += pair * np.logaddexp(0, dv).mean()
            z = pair * expit(dv) / len(p)
            grad += np.bincount(q, z, len(h)) - np.bincount(p, z, len(h))
        reg = 0.00015
        return risk + 0.5 * reg * (u[:-1] @ u[:-1]), np.r_[X.T @ grad + reg * u[:-1], grad.sum()]

    ans = minimize(
        loss,
        np.zeros(X.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 300, "ftol": 1e-10},
    )
    assert ans.success or np.abs(ans.jac).max() < 5e-5
    return (T @ ans.x[:-1] + ans.x[-1]) / 4


def train(args):
    t, e, refresh = args
    if state(t, e, "domain").exists() and not refresh:
        return
    start = perf_counter()
    c = Context(t, e)
    y, g = c.labels()
    m, q = inner_margins(c)
    out = {"Gate": weight_gate(m, q, c.Y, c.G), "MeanGate": q.mean(1)}
    for a in [0.1, 2.0]:
        L = LogisticRegression(C=a).fit(m, c.Y == 0, sample_weight=balance(c.Y, c.G))
        out["Stack" + str(int(10 * a))] = L.decision_function(q) / 4
    parts = c.basic()
    parts["B"] = c.split(c.v[:, PLACE[12:28]])
    z = []
    for name, (x, h) in parts.items():
        a, b = standard(x, h)
        z.append(np.vstack((a, b)) / np.sqrt(a.shape[1]))
    for key, weights in [("Old", [0.26, 0.39, 0.35, 0]), ("Local", [0.182, 0.273, 0.245, 0.30])]:
        u = np.ascontiguousarray(np.column_stack([x * np.sqrt(w) for x, w in zip(z, weights) if w]))
        X, T = u[: len(y)], u[len(y) :]
        D = sq(u, X)
        out[key + "Unit"] = svm(D, y, g, w=np.ones(len(y)))
        for k, w in [("ERM", 0), ("DRO", 15), ("Max", 45), ("Pair", 0)]:
            out[key + k] = logistic(X, T, y, g, w, pair=0.7 if k == "Pair" else 0)
        bad = (m[:, 0 if key == "Old" else 2] * signed(c.Y)) < 0
        for lift in [1.0, 4.0]:
            ww = balance(y, g) * (1 + lift * np.tile(bad, 2))
            out[key + "Hard" + str(int(lift + 1))] = svm(D, y, g, w=ww / ww.mean())
        scale = stable(X * np.sqrt(X.shape[1]), y, g)
        A = u * scale / np.sqrt((scale**2).mean())
        out[key + "Stable"] = svm(sq(A, A[: len(y)]), y, g)
        # Penalize directions of large within-class centroid shift across training people.
        mu = np.array([[X[(g == v) & (y == k)].mean(0) for k in (0, 1)] for v in np.unique(g)])
        drift = (mu - mu.mean(0, keepdims=True)).reshape(-1, X.shape[1])
        vec = np.linalg.svd(drift, full_matrices=False)[2]
        for n in [3, 12]:
            P = vec[:n]
            V = u - 0.6 * (u @ P.T) @ P
            out[key + "Guard" + str(n)] = svm(sq(V, V[: len(y)]), y, g)
        del D
    write(c, "domain", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(train)
