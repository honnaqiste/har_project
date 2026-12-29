"""Training distribution checks with a single Q561 input at evaluation."""

from time import perf_counter
import numpy as np
from data import DATA, state, run
from system6 import Context, dist, svm, write
from micro import PLACE, restore
from spectrum import recover, SLOTS
from alternate import modified
from core import geometry, balance
from domain import inner_margins
from tune import PROFILES

ROT = ["soft", "wide", "axis", "tilt"]
MODES = ROT + ["middle", "early", "late", "hybrid", "triple"]


def features(s, d):
    x = recover(s)
    return [
        x,
        geometry(x)[0],
        s[:, SLOTS],
        d[:, :36],
        d[:, :36][:, np.arange(36) % 12 >= 6],
        d[:, 36:52],
        d[:, 52:],
    ]


def train_data(z, mode, bad):
    ids = z.train
    s = [z.s[ids]]
    d = [z.v[ids][:, PLACE]]
    y = [z.Y]
    g = [z.G]
    hit = [bad]
    if mode in ROT + ["base", "hybrid"]:
        if mode in ROT:
            with np.load(DATA / f"{z.t}_pose.npz") as v:
                i = np.searchsorted(v["index"], ids)
                assert np.array_equal(v["index"][i], ids)
                r = modified(s[0], v[mode][i])
        else:
            r = z.aug
        s.append(r)
        d.append(d[0])
        y.append(y[0])
        g.append(g[0])
        hit.append(bad)
    if mode in ["middle", "early", "late", "triple", "hybrid"]:
        with np.load(DATA / f"{z.t}_shift.npz") as v:
            index = v["index"]
            ok = z.tr[index]
            j = np.searchsorted(ids, index[ok])
            assert np.array_equal(ids[j], index[ok]) and z.tr[ids[j] + 1].all()
            for a in (
                ["early", "late"] if mode == "triple" else ["middle" if mode == "hybrid" else mode]
            ):
                b = v[a][ok]
                s.append(restore(b))
                d.append(b[:, PLACE])
                y.append(z.Y[j])
                g.append(z.G[j])
                hit.append(bad[j] & bad[j + 1])
    return np.vstack(s), np.vstack(d), np.concatenate(y), np.concatenate(g), np.concatenate(hit)


def fit(args):
    t, e, refresh = args
    if state(t, e, "resample").exists() and not refresh:
        return
    start = perf_counter()
    z = Context(t, e, "Q")
    m, _ = inner_margins(z)
    bad = m[:, 2] * (1 - 2 * z.Y) < 0
    out = {}
    q = features(z.s[z.test], z.v[z.test][:, PLACE])
    for mode in MODES:
        s, d, y, g, hit = train_data(z, mode, bad)
        a = features(s, d)
        w = balance(y, g) * (1 + hit)
        tags = ["Split", "Quiet"]
        ds = [0, 0]
        for i, (x, b) in enumerate(zip(a, q)):
            if all(PROFILES[k][i] == 0 for k in tags):
                continue
            mat = dist(x, b)
            for j, k in enumerate(tags):
                if PROFILES[k][i]:
                    ds[j] += PROFILES[k][i] * mat
            del mat
        for k, value in zip(tags, ds):
            name = mode.title() + k
            out[name + "Hard"] = svm(value, y, g, 5, 0.05, w=w / w.mean())
            out[name + "Soft"] = svm(value, y, g, 5, 0.05)
            out[name + "Sharp"] = svm(value, y, g, 3, 0.25)
        del ds, value
    write(z, "resample", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(fit)
