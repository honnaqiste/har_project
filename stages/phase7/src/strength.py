"""Final local sensitivity scan using only Flex. Temperature varies training-group mass."""

import numpy as np
import pandas as pd
import sys
from time import perf_counter
from station import PARAMS
from data import state
from base import execute, jobs_for
from primary import fields
from still import get
from station import base_fit, angular_fit, margins, base_dist
from system6 import substitute
from prepare import RES
from panel import metrics


def setparams():
    table = {}
    for p in [0, 0.5, 1, 1.5, 2, 3]:
        for r in [0, 0.08, 0.16, 0.24]:
            key = f"P{int(p * 10):02}A{round(100 * r):02}"
            table[key] = (0.5, 4, 0.12, r, -p)
    PARAMS.update(table)
    return table


def run(info):
    t, e = info
    f = state(t, e, "strength")
    if f.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    table = setparams()
    params = {}
    ds = base_fit(c, params)
    qs = base_dist(c.v[c.test], c.s[c.test], params)
    x = get(c)["Flex"]
    model = angular_fit(c, ds, x, table)
    m = margins(qs, x[c.test], model, table)
    with np.load(state(t, e, "panel")) as z:
        assert np.array_equal(m["P10A16"], z["Flex_Far"])
    np.savez_compressed(f, index=c.test, **m)
    print(t, e, round(perf_counter() - st, 2), flush=True)


def summary():
    a = []
    for t in ["raw3", "bridge"]:
        parts = []
        for i in range(1, 6):
            c = fields(t, str(i))
            with np.load(state(t, c.e, "strength")) as z, np.load(state(t, c.e, "locomotion")) as d:
                p = {k: substitute(d["p"], z[k]).argmax(1) + 1 for k in z if k != "index"}
                parts.append(pd.DataFrame(p, index=z["index"]))
        v = pd.concat(parts).sort_index()
        v.to_csv(RES / f"{t}_strength.csv", index=False)
        for name in v:
            a.append(
                dict(
                    track=t,
                    recipe=name,
                    scale=int(name[1:3]) * 0.055,
                    alpha=int(name[4:]) * 0.01,
                    **metrics(c.y + 1, c.g, v[name].values),
                )
            )
    d = pd.DataFrame(a)
    d.to_csv(RES / "strength_scores.csv", index=False)
    for t, g in d.groupby("track"):
        print(t, g.pivot(index="scale", columns="alpha", values="errors"))


if __name__ == "__main__":
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
    summary()
