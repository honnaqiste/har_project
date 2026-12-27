"""Declared first comparison. Re-fit routing from a single new vector."""

import numpy as np
import sys
from scipy.special import softmax, expit
from sklearn.svm import SVC
from prepare import DATA
from data import state
from core import balance, Rank
from base import parts, reset, jobs_for, execute
from alternate import modified
from spectrum import recover, SLOTS
from micro import restore, PLACE
from paths import unpack, SPARE
from system6 import dist, svm, substitute, extended
from resample import features
from tune import PROFILES


def fields(t, e):
    c = parts(t, e)
    x = extended(t, c.review, "compass")
    c.v = unpack(x)
    c.s = restore(c.v)
    c.extra = x[:, SPARE]
    return reset(c)


def root(c):
    key = state(c.t, c.e, "route7")
    if key.exists():
        with np.load(key) as z:
            assert np.array_equal(z["index"], c.test)
            return z["p"]
    p = c.root()
    np.savez(key, p=p, index=c.test)
    return p


def motion(c, method="rot"):
    idx = np.flatnonzero(c.tr & (c.y < 3))
    a = c.s[idx]
    if method == "clean":
        return a, idx, c.y[idx], c.g[idx]
    b = modified(a, c.rot[idx] if method == "rot" else c.pt[idx])
    return np.vstack((a, b)), np.tile(idx, 2), np.tile(c.y[idx], 2), np.tile(c.g[idx], 2)


def vote(d, y, g, cost=5, gamma=0.35, weights=None):
    n = len(y)
    K = np.exp(-gamma * d)
    vv = np.asarray(K[:n], order="C", dtype=float)
    w = balance(y, g) if weights is None else weights
    scores = []
    for h in range(3):
        m = SVC(C=cost, kernel="precomputed", cache_size=100).fit(vv, y == h, sample_weight=w)
        scores.append(K[n:, m.support_] @ m.dual_coef_[0] + m.intercept_[0])
    return np.column_stack(scores)


def base_static(c):
    a, b = c.split(c.s, c.aug)
    d, z = c.split(c.v[:, PLACE])
    return features(a, d), features(b, z)


def join(p, st, dt):
    score = substitute(p, st)
    i = p.argmax(1) < 3
    score[i, :3] = softmax(2 * dt[i], axis=1)
    return score


def run(args):
    t, e = args
    f = state(t, e, "primary")
    if f.exists():
        return
    c = fields(t, e)
    p = root(c)
    u, v = base_static(c)
    dist0 = sum(w * dist(x, z) for w, x, z in zip(PROFILES["Quiet"], u, v) if w)
    y, g = c.labels()
    ds = dist(*c.split(c.extra[:, :7]))
    s = svm(0.85 * dist0 + 0.15 * ds, y, g, 5, 0.05)
    quiet = svm(dist0, y, g, 5, 0.05)
    del dist0, ds
    a, ids, y, g = motion(c)
    q = c.s[c.test]
    d = (
        0.55 * dist(recover(a), recover(q))
        + 0.30 * dist(a[:, SLOTS], q[:, SLOTS])
        + 0.15 * dist(c.extra[ids, 7:], c.extra[c.test, 7:])
    )
    z = vote(d, y, g)
    answer = join(p, s, z)
    np.savez(f, index=c.test, p=answer, static=s, dynamic=z, quiet=quiet)
    h = answer.argmax(1)
    err = h != c.y[c.test]
    print(
        t,
        e,
        err.sum(),
        (err & (c.y[c.test] < 3)).sum(),
        (err & (c.y[c.test] >= 3)).sum(),
        flush=True,
    )


if __name__ == "__main__":
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
