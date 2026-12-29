"""Only 21-person fivefold development. Kernel models with prototype shrinkage and paired comparisons."""

import numpy as np
import pandas as pd
import sys
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from time import perf_counter
from prepare import RES
from primary import fields, root, base_static
from stride import get_blocks
from core import standard, sq, balance
from system6 import svm, substitute, dist
from data import state
from base import TRACKS, execute, jobs_for
from tune import PROFILES
from repeat import training_flags
from micro import div, PLACE
from metric import axes


def ratios(v):
    # Vertical vs horizontal, short vs long time scales, sensor ratios. Only stored columns.
    D = v[:, PLACE[:36]].reshape(len(v), 3, 4, 3)
    L = v[:, PLACE[36:52]].reshape(len(v), 4, 4)
    A = D[:, :, :, 0]
    B = D[:, :, :, 2]
    T = L[:, :, 0]

    def multi(x):
        return np.column_stack(
            [div(x[..., a], x[..., b]) for a, b in [(2, 3), (0, 1), (2, 0), (3, 1), (2, 1), (0, 3)]]
        )

    return {
        "Axis": multi(A),
        "Rhythm": multi(B),
        "FloorPair": multi(T),
        "Time": np.column_stack([div(A[:, i, :], A[:, j, :]) for i, j in [(0, 2), (0, 1), (1, 2)]]),
        "Noise": np.column_stack([div(A[:, i, :], T) for i in range(3)]),
        "LocalAxis": np.column_stack([multi(L[:, :, i]) for i in range(4)]),
    }


def embedding(a, b, weights):
    return np.column_stack(
        [np.vstack(standard(x, q)) * np.sqrt(w / x.shape[1]) for x, q, w in zip(a, b, weights) if w]
    ).astype("f")


def centers(z, y, g, nm):
    out = []
    for s in np.unique(g):
        pair = []
        for k in (0, 1):
            group = z[(y == k) & (g == s)]
            pair.append(
                group.mean(0, keepdims=True)
                if nm == 1
                else KMeans(n_clusters=nm, random_state=971, n_init=3).fit(group).cluster_centers_
            )
        out.append(pair)
    return np.asarray(out)


def prototypes(z, y, g, nm):
    a = centers(z[: len(y)], y, g, nm)
    D = sq(z[len(y) :], a.reshape(-1, z.shape[1])).reshape(-1, len(a), 2, nm)
    for beta in [2, 8, 32]:
        f = logsumexp(-beta * D, axis=(1, 3)) / beta
        h = logsumexp(-beta * D, axis=3) / beta
        yield f"Mix{nm}_{beta}", (f[:, 0] - f[:, 1])
        w = np.exp(-beta * 0.5 * (D.min(3).mean(2)))
        yield f"Twin{nm}_{beta}", (w * (h[:, :, 0] - h[:, :, 1])).sum(1) / w.sum(1)


def meta(z, y, g):
    # Suppress training subject midpoints without penalizing class contrast.
    a = centers(z[: len(y)], y, g, 1).squeeze(2)
    mean = a.mean(1)
    means = mean - mean.mean(0)
    intra = a[:, 0] - a[:, 1]
    u = intra.mean(0)
    means -= 0.85 * np.outer(means @ u, u) / (u @ u)
    _, s, v = np.linalg.svd(means, full_matrices=False)
    for r in (2, 6, 12):
        d = z @ v[:r].T
        yield "Style" + str(r), z - 0.85 * d @ v[:r]
    # Learned nonnegative diagonal metric. Cross-person counterexamples matched by proximity.
    x = z[: len(y)]
    ds = sq(x, x)
    ds[g[:, None] == g[None, :]] = np.inf
    for p in (1, 12):

        def diff(same):
            da = np.where((y[:, None] == y[None, :]) == same, ds, np.inf)
            i = np.argpartition(da, p, axis=1)[:, :p]
            a = np.zeros(x.shape[1])
            for j in range(p):
                a += ((x - x[i[:, j]]) ** 2).mean(0)
            return a / p

        po, ne = diff(True), diff(False)
        w = np.clip((ne - po) / (1e-9 + po + ne), -0.5, 0.5)
        for b in (2, 5):
            q = np.exp(b * w)
            yield "Match" + str(p) + "_" + str(b), z * np.sqrt(q / q.mean())


def run(info):
    t, e = info
    dst = state(t, e, "subjects")
    if dst.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    a, b = base_static(c)
    y, g = c.labels()
    n = len(y)
    bad = training_flags(c)
    w = balance(y, g) * (1 + np.tile(bad, 2))
    w /= w.mean()
    out = {}

    def candidate(tag, d, h=True):
        out[tag] = svm(d, y, g, 5, 0.05, w if h else None)

    z = embedding(a, b, PROFILES["Quiet"])
    base = sq(z, z[:n])
    candidate("Quiet", base)
    candidate("Soft", base, False)
    for key, u in meta(z, y, g):
        candidate(key, sq(u, u[:n]))
    for nm in (1, 3):
        for key, v in prototypes(z, y, g, nm):
            out[key] = v
            out[key + "Plus"] = out["Quiet"] + v
    tab = ratios(c.v)
    for k, u in tab.items():
        for r in [0.04, 0.12]:
            candidate(k + str(round(100 * r)), (1 - r) * base + r * dist(*c.split(u)))
    x, q = axes(a[0]), axes(b[0])
    for j in [0, 1]:
        candidate("Energy" + str(j), 0.90 * base + 0.1 * dist(x[j], q[j]))
    for key, v in get_blocks(
        c,
        [
            "s" + k
            for k in [
                "L11",
                "L12",
                "ACFGV",
                "ACFGH",
                "Focus10",
                "HurstGV",
                "Rough5",
                "Flex",
                "AreaV",
                "AbsArea",
                "HArea",
                "HAreaInt",
                "DriftGV",
                "TraceGH",
                "Physics2",
                "Balance",
                "StructAV",
                "QuietGV",
                "Floor",
                "Low10",
                "Noise10",
            ]
        ],
    ).items():
        d = dist(*c.split(v))
        for r in [0.04, 0.12]:
            candidate(key + str(round(100 * r)), (1 - r) * base + r * d)
    np.savez_compressed(dst, index=c.test, **out)
    print(t, e, len(out), round(perf_counter() - st, 2), flush=True)


def collect(kind="subjects", anchor="Quiet"):
    rows = []
    for t in TRACKS:
        parts = []
        for j in range(1, 6):
            c = fields(t, str(j))
            p = root(c)
            with np.load(state(t, c.e, kind)) as z:
                assert np.array_equal(z["index"], c.test)
                h = {k: substitute(p, z[k]).argmax(1) + 1 for k in z if k != "index"}
                parts.append(pd.DataFrame(h, index=c.test))
        h = pd.concat(parts).sort_index()
        assert np.array_equal(h.index, np.arange(len(c.y)))
        h.to_csv(RES / f"{t}_{kind}.csv", index=False)
        for k in h:
            mask = np.isin(c.y, [3, 4])
            old = (h[anchor].values != c.y + 1) & mask
            er = (h[k].values != c.y + 1) & mask
            rows.append(
                dict(
                    track=t,
                    model=k,
                    n=sum(mask),
                    errors=sum(er),
                    fixed=sum(old & ~er),
                    hurt=sum(er & ~old),
                    **{f"S{s}": sum(er & (c.g == s)) for s in (5, 6, 7, 16, 21)},
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / (kind + "_scores.csv"), index=False)
    v = df.pivot(index="model", columns="track", values="errors")
    print(v.assign(total=v.sum(1)).sort_values("total").head(16))


if __name__ == "__main__":
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
    collect()
