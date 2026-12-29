"""Construct the fixed dynamic branch. No outcome statistics from evaluation folds."""

import numpy as np, sys
from time import perf_counter
from base import execute, jobs_for
from primary import fields, root
from fit7 import dynamic_fit, dynamic_predict
from stride import get_blocks
from data import state
from prepare import ROOT


def job(info):
    t, e = info
    path = state(t, e, "locomotion")
    if path.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    x = get_blocks(c, ["dStep2"])["dStep2"]
    m = dynamic_fit(c, x)
    p = dynamic_predict(c.s[c.test], x[c.test], m)
    if e == "0":
        np.savez_compressed(ROOT / "models" / f"{t}_gait.npz", **m)
    if e in list("12345"):
        h = root(c).argmax(1)
        a = np.load(state(t, e, "stride"))["Hip90"]
        u = np.where(h < 3, a.argmax(1), np.minimum(h, 3 + 2 * (h == 5)))
        assert np.array_equal(p.argmax(1), u), (p.argmax(1) != u).sum()
    np.savez_compressed(path, index=c.test, p=p)
    print(t, e, round(perf_counter() - st, 2), flush=True)


if __name__ == "__main__":
    execute(job, jobs_for(sys.argv[2:]), int(sys.argv[1]))
