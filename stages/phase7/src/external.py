"""Nested cross-person evaluation. Fit every inner bank without the outer subject/group."""

import numpy as np
import sys
from time import perf_counter
from base import TRACKS, IDS, execute, jobs_for, reset, keys
from primary import fields
from station import base_fit, angular_fit, base_dist, margins
from data import state
from still import get
from prepare import ROOT
from lock import NAMES, checked


def context(t, e):
    if "-" in e:
        s, k = e.split("-")
        c = fields(t, s)
        c.e = e
        c.va = c.tr & (c.f == int(k))
        c.tr &= ~c.va
        assert not np.any(c.g[c.tr | c.va] == int(s[1:]))
        reset(c)
    else:
        c = fields(t, e)
    return c


def job(info):
    t, e = info
    path = state(t, e, "locked")
    if path.exists():
        return
    st = perf_counter()
    c = context(t, e)
    x = get(c)["Flex"]
    # Keep the six scores for inner selection and ablation. Reuse features and training ranks.
    eligible = e in keys("cv") + keys("loso") + ["0", "hard"] or "-" in e or e in keys("inner")
    names = NAMES if eligible else ["Far"]
    p = {}
    ds = base_fit(c, p)
    mod = angular_fit(c, ds, x, names)
    del ds
    p.update(mod)
    qs = base_dist(c.v[c.test], c.s[c.test], p)
    m = margins(qs, x[c.test], p, names)
    assert all(np.isfinite(v).all() for v in m.values())
    if e == "0":
        np.savez_compressed(ROOT / "models" / f"{t}_static.npz", **p)
    if e in keys("cv"):
        with np.load(state(t, e, "panel")) as z:
            for k in names:
                assert np.array_equal(m[k], z["Flex_" + k])
    np.savez_compressed(path, index=c.test, train=np.unique(c.g[c.tr]), **m)
    print(t, e, round(perf_counter() - st, 2), flush=True)


def inner(c):
    assert c.e in keys("cv") + keys("loso") + ["0"]
    idx = np.flatnonzero(c.tr)
    out = np.full((len(c.g), len(NAMES)), np.nan)
    for k in np.unique(c.f[idx]):
        e = (
            (c.e + "-" + str(k))
            if c.e.startswith("s")
            else "".join(sorted(("" if c.review else c.e) + str(k)))
        )
        a = idx[c.f[idx] == k]
        with np.load(state(c.t, e, "locked")) as z:
            assert set(z["train"]) == set(c.g[idx]) - set(c.g[a])
            j = np.searchsorted(z["index"], a)
            assert np.array_equal(z["index"][j], a)
            assert np.isnan(out[a]).all()
            out[a] = np.stack([z[n][j] for n in NAMES], axis=1)
    assert np.isfinite(out[idx]).all() and np.isnan(out[c.test]).all()
    i = idx[np.isin(c.y[idx], [3, 4])]
    er = (out[i] < 0) != (c.y[i] == 4)[:, None]
    avg = np.mean([er[c.g[i] == s].mean(0) for s in np.unique(c.g[i])], axis=0)
    best = min(range(len(NAMES)), key=lambda j: (er[:, j].sum(), avg[j], j))
    return NAMES[best], [
        dict(
            track=c.t,
            outer=c.e,
            n=len(i),
            candidate=k,
            errors=er[:, j].sum(),
            person_error=avg[j],
            chosen=j == best,
        )
        for j, k in enumerate(NAMES)
    ]


def tasks(items):
    for key in items:
        if key == "leaveinner":
            for s in IDS:
                for k in keys("cv"):
                    for t in TRACKS:
                        yield t, "s" + str(s) + "-" + k
        else:
            yield from jobs_for([key])


if __name__ == "__main__":
    checked()
    execute(job, list(tasks(sys.argv[2:])), int(sys.argv[1]))
