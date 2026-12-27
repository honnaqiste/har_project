"""Subject splits, two fully retrained controls, shared fold context."""

import sys, itertools
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from data import matrix, state, FOLDS
from prepare import DATA, ROOT, RES
from core import standard, balance
from alternate import modified
from micro import restore, PLACE
from spectrum import SLOTS
from system6 import Context, substitute
from repeat import fixed, rot_seed

TRACKS = ["raw3", "bridge"]
IDS = sorted(pd.read_csv(ROOT / "inputs/subject_folds.csv").subject.tolist())
ORDER = list(map(str, FOLDS))


def keys(kind):
    return {
        "cv": ORDER,
        "inner": ["".join(map(str, x)) for x in itertools.combinations(FOLDS, 2)],
        "loso": ["s" + str(i) for i in IDS],
        "hard": ["hard"],
        "review": ["0"],
        "groups": [f"r{k}_{i}" for k in range(1, 6) for i in ORDER],
        "seeds": [f"a{k}_{i}" for k in range(1, 5) for i in ORDER],
    }[kind]


def group_assignment(k, g):
    ids = np.random.default_rng(70700 + k).permutation(IDS)
    return np.array([np.flatnonzero(ids == i)[0] % 5 + 1 for i in g])


def parts(t, e):
    seed = 0
    b = e
    if e.startswith("a"):
        seed = int(e[1])
        b = e[-1]
    if e.startswith("r") or e == "hard":
        b = "all"
    z = Context(t, b, "Q", seed)
    z.e = e
    if e.startswith("r") or e == "hard":
        if e == "hard":
            z.va = np.isin(z.g, [5, 6, 7])
        else:
            z.f = group_assignment(int(e[1]), z.g)
            z.va = z.f == int(e[-1])
        z.tr = ~z.va
    return reset(z)


def reset(z):
    assert set(z.g[z.va]).isdisjoint(z.g[z.tr])
    z.train = np.flatnonzero(z.tr & np.isin(z.y, [3, 4]))
    z.test = np.flatnonzero(z.va)
    z.Y = z.y[z.train] - 3
    z.G = z.g[z.train]
    z.F = z.f[z.train]
    z.aug = modified(z.s[z.train], z.rot[z.train])
    return z


def smooth(c):
    i = np.flatnonzero(c.tr)
    v = np.vstack((c.s[i], modified(c.s[i], c.rot[i])))
    x, q = standard(v, c.s[c.va])
    d = np.tile(c.v[i][:, PLACE[:36]], (2, 1))
    d, z = standard(d, c.v[c.va][:, PLACE[:36]])
    j = np.arange(36) % 12 >= 6

    def assemble(a, b):
        return np.ascontiguousarray(
            np.column_stack(
                [
                    u * np.sqrt(w / u.shape[1])
                    for u, w in [(a, 0.63), (a[:, SLOTS], 0.17), (b, 0.1), (b[:, j], 0.1)]
                ]
            )
        )

    y, g = np.tile(c.y[i], 2), np.tile(c.g[i], 2)
    mod = SVC(C=10, gamma=0.1, kernel="rbf", cache_size=390)
    return mod.fit(assemble(x, d), y, sample_weight=balance(y, g)).predict(assemble(q, z)) + 1


def job(info):
    t, e, action = info
    start = perf_counter()
    f = state(t, e, action)
    if f.exists():
        return
    c = parts(t, e)
    ids = c.test
    if action == "one":
        h = smooth(c)
        name = "QSmooth"
        v = {name: h}
    else:
        p = c.root()
        m = fixed(c)
        h = substitute(p, m["Quartet"]).argmax(1) + 1
        name = "Quartet"
        v = {name: h, "p": p, **m.copy()}
        v["margin"] = m["Quartet"]
        v["Quartet"] = h
    if e in ORDER or e == "0":
        split = "review" if e == "0" else "cv"
        a = pd.read_csv(ROOT / "inputs" / f"{t}_{split}_windows.csv")
        u = a[a.fold == int(e)]
        assert np.array_equal(c.m.loc[ids, ["subject", "row", "y"]], u[["subject", "row", "y"]])
        assert np.array_equal(h, u[name]), (t, e, name, (h != u[name]).sum())
    elif e.startswith("s") or e.startswith("a"):
        if name == "Quartet":
            a = pd.read_csv(ROOT / "inputs" / f"{t}_repeated.csv")
            key = "LOSO" if e[0] == "s" else "seed" + str(410 + int(e[1]))
            assert np.array_equal(a[a.check == key].iloc[ids].Quartet, h)
    np.savez_compressed(f, index=ids, **v)
    print(
        t,
        e,
        name,
        len(h),
        int((h != c.y[ids] + 1).sum()),
        round(perf_counter() - start, 1),
        flush=True,
    )


def jobs_for(which):
    for k in which:
        for e in keys(k):
            for t in TRACKS:
                yield t, e


def execute(worker, items, n):
    if n == 1:
        for item in items:
            worker(item)
    else:
        with ProcessPoolExecutor(n) as pool:
            list(pool.map(worker, items))


if __name__ == "__main__":
    action = sys.argv[1]
    n = int(sys.argv[2])
    tasks = sys.argv[3:]
    if action == "rotate":
        execute(rot_seed, [(t, i) for i in range(1, 5) for t in TRACKS], n)
    else:
        execute(job, [(t, k, action) for t, k in jobs_for(tasks)], n)
