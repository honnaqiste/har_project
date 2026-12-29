"""A small normalized embedding. Analytic gradients are tested against finite differences."""

import time
import numpy as np
from scipy.special import softmax, logsumexp
from data import NODES, run, matrix, masks, savepred, state
from models import Rank

SEEDS = (23, 67, 109)
LOSSES = ("CE", "Sup", "Cross")
EPOCHS = 28


def init(r, d, k):
    return [
        r.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32)
        for a, b in [(d, 96), (96, 32), (32, k)]
    ]


def forward(p, x, drop=1.0):
    h = np.maximum(x @ p[0], 0) * drop
    q = h @ p[1]
    norm = np.sqrt((q * q).sum(1, keepdims=True) + 1e-8)
    u = q / norm
    logits = 4 * u @ p[2]
    return logits, u, norm, h


def contrast(u, y, g, kind):
    # In Cross, exclude same-person pairs entirely (also from the denominator).
    # An anchor without valid positives is omitted from the mean, but remains a key.
    eligible = g[:, None] != g if kind == "Cross" else ~np.eye(len(g), dtype=bool)
    pos = eligible & (y[:, None] == y)
    count = pos.sum(1, keepdims=True)
    valid = count > 0
    if not valid.any():
        return 0.0, np.zeros_like(u)
    target = pos.astype(u.dtype) / np.maximum(count.astype(u.dtype), 1)
    tau = 0.2
    z = (u @ u.T) / tau
    z[~eligible] = -1e5
    lp = z - logsumexp(z, axis=1, keepdims=True)
    dz = (np.exp(lp) - target) * valid / float(valid.sum())
    return -(target * lp).sum() / float(valid.sum()), (dz + dz.T) @ u / tau


def lossgrad(p, x, y, g, kind, drop=1.0):
    logits, u, norm, h = forward(p, x, drop)
    lp = logits - logsumexp(logits, axis=1, keepdims=True)
    j = (np.arange(len(y)), y)
    loss = -lp[j].mean()
    dz = np.exp(lp)
    dz[j] -= 1
    dz *= 4 / len(y)
    du = dz @ p[2].T
    if kind != "CE":
        ll, d = contrast(u, y, g, kind)
        loss = loss + 0.35 * ll
        du = du + 0.35 * d
    dq = (du - u * (du * u).sum(1, keepdims=True)) / norm
    dh = (dq @ p[1].T) * (h > 0) * drop
    return loss, [x.T @ dh, h.T @ dq, u.T @ dz]


def train(x, y, g, kind, seed):
    r = np.random.default_rng(seed)
    p = init(r, x.shape[1], int(y.max()) + 1)
    x = x.astype(np.float32)
    m, v = [[np.zeros_like(w) for w in p] for _ in range(2)]
    step = 0
    curve = []
    # Each person-class cell appears equally often (three draws per batch).
    cells = [np.flatnonzero(10 * g + y == k) for k in np.unique(10 * g + y)]
    batch = 3 * len(cells)
    steps = int(np.ceil(len(x) / batch))
    for ep in range(EPOCHS):
        lr = 0.0018 * (0.15 + 0.85 * (1 + np.cos(np.pi * ep / EPOCHS)) * 0.5)
        ix = np.stack([c[r.integers(len(c), size=(steps, 3))] for c in cells], axis=1).reshape(
            steps, batch
        )
        losses = []
        for ids in ix:
            step += 1

            def mask(d, p):
                return (r.random((batch, d), dtype=np.float32) >= p).astype(np.float32) / (1 - p)

            loss, grad = lossgrad(
                p, x[ids] * mask(x.shape[1], 0.18), y[ids], g[ids], kind, mask(96, 0.25)
            )
            losses.append(loss)
            for j, d in enumerate(grad):
                m[j] *= 0.9
                m[j] += 0.1 * d
                v[j] *= 0.999
                v[j] += 0.001 * d * d
                p[j] *= 1 - lr * 0.01
                p[j] -= (lr / (1 - 0.9**step)) * m[j] / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
        curve.append(float(np.mean(losses)))
    return p, curve


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "metric")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = time.perf_counter()
    out, history = {}, {}
    for node, s in NODES.items():
        train_ids = tr & (y >= s.start) & (y < s.stop)
        r = Rank().fit(X[train_ids])
        a = r.transform(X[train_ids]).astype(np.float32)
        b = r.transform(X[va]).astype(np.float32)
        labels, ids = y[train_ids] - s.start, g[train_ids]
        for name in LOSSES:
            for seed in SEEDS:
                net, curve = train(a, labels, ids, name, seed)
                key = node + name + str(seed)
                out[key] = softmax(forward(net, b)[0], axis=1)
                history[key] = curve
    np.savez_compressed(state(track, e, "curve"), **history)
    savepred(dest, va, out)
    print(track, e, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
