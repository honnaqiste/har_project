"""Fold membership and result locations. Development never loads review features."""

import argparse
import itertools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from prepare import ROOT, DATA, load

NODES = {"d": slice(0, 3), "s": slice(3, 5)}
FOLDS = tuple(range(1, 6))


def matrix(track, review=False):
    X, meta, _ = load(track)
    f = pd.read_csv(ROOT / "inputs/subject_folds.csv").set_index("subject").fold
    meta["fold"] = meta.subject.map(f).astype(int)
    assert set(meta.subject) == set(f.index)
    if review:
        a, b, _ = load(track, "test")
        assert not set(meta.subject) & set(b.subject)
        X = np.vstack((X, a))
        meta = pd.concat([meta, b.assign(fold=0)], ignore_index=True)
    return X, meta, meta.y.values - 1, meta.subject.values, meta.fold.values


def masks(f, g, ex):
    val = np.isin(f, [int(j) for j in ex])
    tr = (~val) & (f > 0)
    assert not set(g[tr]) & set(g[val]) and val.sum() > 0
    return tr, val


def jobs():
    p = argparse.ArgumentParser()
    p.add_argument("track", choices=["bridge", "raw3"])
    p.add_argument("stage", choices=["outer", "inner", "review", "cv"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--refresh", action="store_true")
    a = p.parse_args()
    folds = []
    if a.stage in ["cv", "outer"]:
        folds += list(map(str, FOLDS))
    if a.stage in ["cv", "inner"]:
        folds += ["".join(map(str, b)) for b in itertools.combinations(FOLDS, 2)]
    if a.stage == "review":
        folds = ["0"]
    return a, [(a.track, c, a.refresh) for c in folds]


def run(job):
    a, b = jobs()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(job, b))


def savepred(path, index, z):
    for k, p in z.items():
        assert (
            np.all(np.isfinite(p))
            and len(p) == int(index.sum())
            and np.allclose(p.sum(axis=1), 1, atol=2e-6)
        ), k
    np.savez_compressed(
        path, index=np.flatnonzero(index), **{k: p.astype("float32") for k, p in z.items()}
    )


def state(track, ex, kind):
    return DATA / f"{track}_{ex}_{kind}.npz"
