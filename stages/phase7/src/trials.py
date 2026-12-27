"""Fair feature screening. Only base and one <=7 or <=4 block per experiment."""

import sys
import numpy as np
import pandas as pd
from time import perf_counter
from prepare import DATA, RES
from primary import fields, root, motion, vote
from data import state
from base import jobs_for, execute
from micro import PLACE
from spectrum import SLOTS, recover
from resample import features
from system6 import dist, svm, substitute
from tune import PROFILES


def experiment(info):
    t, e = info
    f = state(t, e, "trials")
    if f.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    p = root(c)
    with np.load(DATA / f"{t}_train_probes.npz") as u:
        blocks = dict(u)
    v = {}
    # Rotation is omitted during preliminary screening.
    for typ in ["s", "d"]:
        if typ == "s":
            i = c.train
            a, b = features(c.s[i], c.v[i][:, PLACE]), features(c.s[c.test], c.v[c.test][:, PLACE])
            ref = sum(w * dist(x, y) for w, x, y in zip(PROFILES["Quiet"], a, b) if w)

            def train(d):
                m = svm(d, c.Y, c.G, 5, 0.05)
                return substitute(p, m).argmax(1) + 1
        else:
            a, i, y, g = motion(c, "clean")
            z = c.s[c.test]
            ref = 0.65 * dist(recover(a), recover(z)) + 0.35 * dist(a[:, SLOTS], z[:, SLOTS])

            def train(d):
                m = vote(d, y, g)
                return np.where(p.argmax(1) < 3, m.argmax(1), p.argmax(1)) + 1

        v[typ + "Anchor"] = train(ref)
        for k, x in blocks.items():
            if k[0] != typ:
                continue
            v[k] = train(0.92 * ref + 0.08 * dist(x[i], x[c.test]))
        del ref
    np.savez_compressed(f, index=c.test, **v)
    print(t, e, len(v), round(perf_counter() - st, 1), flush=True)


def summary():
    rows = []
    for t in ["raw3", "bridge"]:
        m = pd.read_csv(RES / f"{t}_map.csv") if (RES / f"{t}_map.csv").exists() else None
        frames = []
        cand = []
        for i in range(1, 6):
            c = fields(t, str(i))
            with np.load(state(t, str(i), "trials")) as u:
                v = dict(u)
                idx = v.pop("index")
                assert np.array_equal(c.test, idx)
                h = pd.DataFrame(v, index=idx)
                cand = h.columns.tolist()
                frames.append(h)
        h = pd.concat(frames).sort_index()
        assert np.array_equal(h.index, np.arange(len(c.y)))
        h.to_csv(RES / f"{t}_screen.csv", index=False)
        for k in cand:
            use = np.isin(c.y, [3, 4]) if k[0] == "s" else c.y < 3
            err = (h[k].values != c.y + 1) & use
            old = (h[k[0] + "Anchor"].values != c.y + 1) & use
            rows.append(
                dict(
                    track=t,
                    branch=k[0],
                    block=k[1:],
                    n=sum(use),
                    errors=sum(err),
                    fixed=sum(old & ~err),
                    hurt=sum(err & ~old),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(RES / "probe_scores.csv", index=False)
    for k in ("s", "d"):
        v = df[df.branch == k].pivot(index="block", columns="track", values="errors")
        print(v.assign(total=v.sum(axis=1)).sort_values("total").head(12), v.loc["Anchor"])


if __name__ == "__main__":
    execute(experiment, jobs_for(["cv"]), int(sys.argv[1]))
    summary()
