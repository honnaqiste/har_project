"""Compare single-vector static recipes under one fixed locomotion path on historical CV."""

import numpy as np
import pandas as pd
import sys
from time import perf_counter
from data import state
from base import TRACKS, execute, jobs_for
from primary import fields
from prepare import RES
from station import PARAMS, MIX, base_fit, angular_fit, base_dist, margins, mixture
from system6 import substitute
from still import get

BLOCKS = ["Contrast", "RollMin", "Tone", "Flex", "Lag"]


def run(info):
    t, e = info
    f = state(t, e, "panel")
    if f.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    with np.load(state(t, e, "locomotion")) as z:
        assert np.array_equal(z["index"], c.test)
        p = z["p"]
    params = {}
    ds = base_fit(c, params)
    qs = base_dist(c.v[c.test], c.s[c.test], params)
    v = get(c)
    out = {}
    for b in BLOCKS:
        x = v[b]
        model = angular_fit(c, ds, x, PARAMS)
        m = margins(qs, x[c.test], model, PARAMS)
        for k, z in mixture(m, list(PARAMS) + list(MIX)).items():
            out[b + "_" + k] = z
    np.savez_compressed(f, index=c.test, **out)
    print(t, e, len(out), round(perf_counter() - st, 1), flush=True)


def metrics(y, g, h):
    er = y != h
    count = np.zeros((max(g) + 1, 6, 6), int)
    np.add.at(count, (g, y - 1, h - 1), 1)
    cm = count[np.unique(g)]
    f = 2 * np.diagonal(cm, axis1=1, axis2=2) / np.maximum(cm.sum(1) + cm.sum(2), 1)
    f = f.mean(1)
    return dict(
        n=len(y),
        errors=er.sum(),
        acc=1 - er.mean(),
        person=f.mean(),
        worst=f.min(),
        tail=np.sort(f)[:5].mean(),
        ss=sum(er & np.isin(y, [4, 5])),
        hard=sum(er & np.isin(g, [5, 6, 7])),
    )


def collect():
    rows = []
    for t in TRACKS:
        frames = []
        for j in range(1, 6):
            e = str(j)
            c = fields(t, e)
            with np.load(state(t, e, "panel")) as u, np.load(state(t, e, "locomotion")) as r:
                assert np.array_equal(u["index"], r["index"])
                h = {k: substitute(r["p"], u[k]).argmax(1) + 1 for k in u if k != "index"}
                frames.append(pd.DataFrame(h, index=u["index"]))
        d = pd.concat(frames).sort_index()
        assert np.array_equal(d.index, np.arange(len(c.y)))
        d.to_csv(RES / f"{t}_panel.csv", index=False)
        for k in d:
            rows.append(dict(track=t, recipe=k, **metrics(c.y + 1, c.g, d[k].values)))
    a = pd.DataFrame(rows)
    a.to_csv(RES / "panel_scores.csv", index=False)
    b = a.pivot(index="recipe", columns="track", values="errors")
    b["maxerror"] = b.div([6752, 6191]).max(1)
    b["total"] = b.raw3 + b.bridge
    b["person"] = a.groupby("recipe").person.mean()
    b = b.sort_values(
        ["maxerror", "total", "person", "recipe"], ascending=[True, True, False, True]
    )
    b.to_csv(RES / "ranking.csv")
    print(b.head(12))


if __name__ == "__main__":
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
    collect()
