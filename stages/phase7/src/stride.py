"""Gait kernel and orientation-conditional routing. All frequency features are per-window."""

from time import perf_counter
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from base import execute, jobs_for, TRACKS
from data import DATA, state
from prepare import RES
from core import standard, stable, sq, gatefit, weight
from primary import fields, motion, vote, root
from system6 import dist
from spectrum import SLOTS, recover

COMMON = {
    "Base": (None, 0, 5, 0.35),
    "Linear": (None, 0, 10, 0.12),
    "Sharp": (None, 0, 5, 0.65),
    "Step": ("Step3", 0.04, 5, 0.35),
    "Light": ("Step3", 0.015, 5, 0.35),
    "Hip": ("Step2", 0.04, 5, 0.35),
    "Phase": ("PhaseH3", 0.04, 5, 0.35),
    "Impact": ("Impact2", 0.04, 5, 0.35),
    "Tempo": ("Step3", 0.04, 10, 0.12),
}


def get_blocks(c, keys):
    def part(k):
        with np.load(DATA / f"{c.t}_{k}_probes.npz") as z:
            return {a: z[a] for a in keys}

    r = part("train")
    if c.review:
        q = part("test")
        r = {k: np.vstack((r[k], q[k])) for k in keys}
    return r


def distance(a, z, y, g, isstable):
    x, q = standard(recover(a), recover(z))
    if isstable:
        w = stable(x, y, g)
        x *= w
        q *= w
    u = np.vstack((x, q)).astype("f")
    return 0.65 * sq(u, u[: len(y)]) / u.shape[1] + 0.35 * dist(a[:, SLOTS], z[:, SLOTS])


def scores(c, specs=COMMON):
    keys = sorted({"d" + k[0] for k in specs.values() if k[0]})
    blocks = get_blocks(c, keys)
    q = c.s[c.test]
    res = {}
    for method in ["pitch", "rot"]:
        a, i, y, g = motion(c, method)
        D = distance(a, q, y, g, method == "rot")
        for name, (key, r, cost, gamma) in specs.items():
            if r:
                b = blocks["d" + key]
                d = (1 - r) * D + r * dist(b[i], b[c.test])
            else:
                d = D
            res[name + method] = softmax(2 * vote(d, y, g, cost, gamma), axis=1)
            del d
        del D
    for band in [0.75, 0.9, 1.0]:
        w = weight(q, gatefit(c.s[c.tr & (c.y < 3)], q=band))
        for name in specs:
            res[name + str(int(band * 100))] = (1 - w) * res[name + "pitch"] + w * res[name + "rot"]
    return res


def job(args):
    t, e = args
    dst = state(t, e, "stride")
    if dst.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    data = scores(c)
    np.savez_compressed(dst, index=c.test, **data)
    print(t, e, round(perf_counter() - st, 1), flush=True)


def collect():
    rows = []
    for t in TRACKS:
        pred = []
        for k in range(1, 6):
            c = fields(t, str(k))
            p = root(c).argmax(1)
            with np.load(state(t, c.e, "stride")) as d:
                h = {a: np.where(p < 3, d[a].argmax(1), p) + 1 for a in d.files if a != "index"}
                assert np.array_equal(c.test, d["index"])
                pred.append(pd.DataFrame(h, index=c.test))
        df = pd.concat(pred).sort_index()
        assert np.array_equal(df.index, np.arange(len(c.y)))
        df.to_csv(RES / f"{t}_stride.csv", index=False)
        for name in df:
            er = (df[name].values != c.y + 1) & (c.y < 3)
            old = (df.Base90.values != c.y + 1) & (c.y < 3)
            rows.append(
                dict(
                    track=t,
                    model=name,
                    n=sum(c.y < 3),
                    errors=er.sum(),
                    fixed=(~er & old).sum(),
                    hurt=(er & ~old).sum(),
                    **{"S" + str(s): sum(er & (c.g == s)) for s in [5, 6, 7, 14, 19, 25]},
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "stride_scores.csv", index=False)
    p = df.pivot(index="model", columns="track", values="errors")
    print(p.assign(total=p.sum(1)).sort_values("total").head(16))


if __name__ == "__main__":
    execute(job, jobs_for(["cv"]), int(sys.argv[1]))
    collect()
