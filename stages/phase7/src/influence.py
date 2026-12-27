"""One training-person deletion at fixed model and fixed training headcount, post hoc."""

import numpy as np
import pandas as pd
import sys
from primary import fields
from base import TRACKS, IDS, reset, execute
from station import base_fit, angular_fit, base_dist, margins
from fit7 import dynamic_fit, dynamic_predict
from system6 import substitute
from stride import get_blocks
from still import get
from prepare import RES
from data import state


def case(args):
    t, s, g = args
    dst = state(t, f"fixed{s}", "minus" + str(g))
    if dst.exists():
        return
    c = fields(t, "s" + str(s))
    c.tr &= c.g != g
    reset(c)
    assert set(c.g[c.tr]) == set(IDS) - {s, g}
    j = c.test
    x = get_blocks(c, ["dStep2"])["dStep2"]
    d = dynamic_predict(c.s[j], x[j], dynamic_fit(c, x))
    z = get(c)["Flex"]
    a = {}
    ds = base_fit(c, a)
    q = base_dist(c.v[j], c.s[j], a)
    p = angular_fit(c, ds, z, ["Far"])
    h = substitute(d, margins(q, z[j], p, ["Far"])["Far"]).argmax(1) + 1
    np.savez(dst, row=c.m.row.values[j], h=h)
    print(t, s, g, sum(h != c.y[j] + 1), flush=True)


def summary(tasks):
    rows = []
    allrows = []
    for t in TRACKS:
        v = pd.read_csv(RES / f"{t}_loso_windows.csv")
        for a, s, g in tasks:
            if t != a:
                continue
            x = v[v.subject == s]
            with np.load(state(t, f"fixed{s}", "minus" + str(g))) as z:
                assert np.array_equal(x.row, z["row"])
                y = x.y.values
                h = z["h"]
            before = (x.Flex != x.y).values
            after = h != y
            rows.append(
                dict(
                    track=t,
                    target=s,
                    excluded=g,
                    base=sum(before),
                    errors=sum(after),
                    extra=sum(after) - sum(before),
                    dynamic=sum(after & (y < 4)),
                    static=sum(after & (y >= 4)),
                    fixed=sum(~after & before),
                    added=sum(after & ~before),
                )
            )
            allrows.append(
                x[["subject", "row", "y", "Flex"]].assign(track=t, excluded=g, without=h)
            )
    q = pd.DataFrame(rows)
    q.to_csv(RES / "delete_one.csv", index=False)
    pd.concat(allrows).to_csv(RES / "delete_one_windows.csv", index=False)
    for _, v in q.groupby(["track", "target"]):
        print(v.nlargest(3, "extra").to_string(index=False))


if __name__ == "__main__":
    tasks = [(t, s, g) for s in [25, 6] for g in IDS if s != g for t in TRACKS]
    execute(case, tasks, int(sys.argv[1]))
    summary(tasks)
