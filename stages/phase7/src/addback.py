"""Post-hoc factorial training-cohort diagnostic. Each evaluated subject stays out of training."""

from itertools import combinations
import sys
import math
import pandas as pd
import numpy as np
from data import state
from prepare import RES
from base import TRACKS, IDS, reset, execute
from primary import fields
from station import base_fit, angular_fit, base_dist, margins
from fit7 import dynamic_fit, dynamic_predict
from system6 import substitute
from stride import get_blocks
from still import get

POOLS = {5: [6, 7], 6: [5, 7], 7: [5, 6], 25: [11, 27, 30]}


def name(q):
    return "+".join(map(str, sorted(q))) if q else "none"


def subsets(q):
    return [frozenset(a) for k in range(len(q) + 1) for a in combinations(sorted(q), k)]


def fit(args):
    t, s, p = args
    dst = state(t, "subject" + str(s), "with" + name(p))
    if dst.exists():
        return
    c = fields(t, "s" + str(s))
    pool = set(POOLS[s])
    idx = c.test
    c.tr &= ~np.isin(c.g, list(pool - set(p)))
    reset(c)
    assert set(c.g[c.tr]) == set(IDS) - {s} - (pool - set(p))
    x = get_blocks(c, ["dStep2"])["dStep2"]
    net = dynamic_fit(c, x)
    d = dynamic_predict(c.s[idx], x[idx], net)
    del net
    z = get(c)["Flex"]
    a = {}
    ds = base_fit(c, a)
    b = angular_fit(c, ds, z, ["Far"])
    del ds
    q = base_dist(c.v[idx], c.s[idx], a)
    m = margins(q, z[idx], b, ["Far"])["Far"]
    h = substitute(d, m).argmax(1) + 1
    ref = None
    if len(p) == len(pool):
        ref = pd.read_csv(RES / f"{t}_loso_windows.csv")
    elif not p:
        if s == 25:
            ref = pd.read_csv(RES / f"{t}_repeat.csv").query("check=='group1'")
            assert (
                set(ref.loc[ref.fold == ref.loc[ref.subject == 25, "fold"].iloc[0], "subject"])
                == {s} | pool
            )
        else:
            ref = pd.read_csv(RES / f"{t}_hard_windows.csv")
    if ref is not None:
        v = ref[ref.subject == s]
        assert np.array_equal(v.row, c.m.loc[idx, "row"])
        assert np.array_equal(v.Flex, h)
    np.savez_compressed(
        dst,
        pred=h,
        index=idx,
        row=c.m.loc[idx, "row"].values,
        y=c.y[idx] + 1,
        train=np.array(sorted(set(c.g[c.tr]))),
    )
    print(t, s, name(p), (h != c.y[idx] + 1).sum(), flush=True)


def summary():
    rows = []
    table = []
    features = []
    for s, u in POOLS.items():
        for t in TRACKS:
            values = {}
            for p in subsets(u):
                with np.load(state(t, "subject" + str(s), "with" + name(p))) as z:
                    h = z["pred"]
                    y = z["y"]
                    er = y != h
                    assert s not in z["train"]
                    values[p] = np.array([er.sum(), (er & (y < 4)).sum(), (er & (y >= 4)).sum()])
                    table.append(
                        pd.DataFrame(
                            dict(track=t, target=s, added=name(p), row=z["row"], y=y, Flex=h)
                        )
                    )
                    rows.append(
                        dict(
                            track=t,
                            target=s,
                            added=name(p),
                            trained=" ".join(map(str, z["train"])),
                            ntrain=len(z["train"]),
                            n=len(y),
                            errors=er.sum(),
                            dynamic=values[p][1],
                            static=values[p][2],
                            acc=1 - er.mean(),
                        )
                    )
            delta = values[frozenset()] - values[frozenset(u)]
            sv = []
            for k in u:
                rest = set(u) - {k}
                v = sum(
                    (values[p] - values[p | {k}]) / (len(u) * math.comb(len(u) - 1, len(p)))
                    for p in subsets(rest)
                )
                sv.append(v)
                features.append(
                    dict(
                        track=t,
                        target=s,
                        donor=k,
                        recovered=v[0],
                        dynamic=v[1],
                        static=v[2],
                        endpoint_gain=delta[0],
                    )
                )
            assert np.allclose(np.sum(sv, axis=0), delta)
    pd.DataFrame(rows).to_csv(RES / "addback.csv", index=False)
    pd.concat(table, ignore_index=True).to_csv(RES / "addback_windows.csv", index=False)
    d = pd.DataFrame(features)
    d.to_csv(RES / "contributions.csv", index=False)
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    execute(
        fit,
        [(t, s, p) for s, others in POOLS.items() for p in subsets(others) for t in TRACKS],
        int(sys.argv[1]),
    )
    summary()
