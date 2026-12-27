"""Development follow-up, Q561. All distance components computed from a single vector."""

import numpy as np
from data import run, DATA, state
from prepare import RES
from micro import div, rms, signal, temporal, raw, PLACE, restore
from system6 import Context, dist, svm, write
import pandas as pd
import sys
from time import perf_counter


def delta(w, lags=(1, 5, 15)):
    u, *xs = signal(w)
    out = {}
    for k in lags:
        for s, z in zip(["av", "ah", "gv", "gh"], xs):
            a = z[:, k:] - z[:, :-k]
            n = np.linalg.norm(a, axis=2)
            out[f"D.{k}.{s}.floor"] = np.quantile(n, 0.25, axis=1)
            out[f"D.{k}.{s}.mass"] = div(np.median(n, axis=1), rms(a))
            out[f"D.{k}.{s}.depth"] = div(n.mean(1), rms(z))
    out.update({k: x for k, x in temporal(w).items() if k.startswith("B.")})
    for j in [0, 2, 3]:
        out["R." + ["av", "ah", "gv", "gh"][j]] = rms(xs[j])
    assert len(out) == 55
    return np.column_stack(list(out.values())), list(out)


def build(t, s):
    w = raw(t, s)
    S = np.load(DATA / f"{t}_{s}_spec.npy")
    V = S.copy()
    for i in range(0, len(w), 256):
        v, n = delta(w[i : i + 256])
        V[i : i + len(v), PLACE] = v
    if s == "train":
        with np.load(DATA / f"{t}_train_extra.npz") as z:
            assert np.array_equal(z["diff"], V[:, PLACE[:36]])
    assert np.max(abs(restore(V) - S)) < 1e-11
    np.save(DATA / f"{t}_{s}_Q.npy", V)
    p = RES / f"{t}_{s}_slots.csv"
    d = pd.read_csv(p)
    d["Q561"] = d.S561
    d.loc[PLACE, "Q561"] = n
    d.to_csv(p, index=False)
    print(t, s, len(V), "Q561", flush=True)


def pieces(c, rotate=True):
    view = c.basic(rotate)
    Z = c.v[:, PLACE]
    groups = {"D": Z[:, :36], "L": Z[:, 36:52], "R": Z[:, 52:]}
    return {**view, **{k: c.split(a, rotate=rotate) for k, a in groups.items()}}


def runbank(arg):
    t, e, refresh = arg
    if state(t, e, "delta").exists() and not refresh:
        return
    start = perf_counter()
    c = Context(t, e, "Q")
    out = {}
    for rot in [True, False]:
        y, g = c.labels(rot)
        views = pieces(c, rot)
        U, G, S, D, L = [dist(*views[k]) for k in ["O", "G", "S", "D", "L"]]
        B = 0.26 * U + 0.39 * G + 0.35 * S
        H = 0.7 * B + 0.30 * D

        def put(k, Q, cost=1.0, b=0.1):
            out[("" if rot else "Clean") + k] = svm(Q, y, g, cost, b)

        put("Delta", H)
        put("DeltaLocal", 0.60 * B + 0.20 * D + 0.20 * L)
        put("DeltaLite", 0.8 * B + 0.2 * D)
        put("DeltaPlus", 0.55 * B + 0.45 * D)
        put("Reg", H, 0.5, 0.05)
        put("Loose", H, 3, 0.25)
        put("Lap", np.sqrt(H), 10, 0.55)
        put("Soft", H, 5, 0.05)
        put("Strong", H, 1, 0.35)
        put("Flat", 0.7 * U + 0.30 * D)
        put("Geo", 0.7 * G + 0.30 * D)
        put("Spec", 0.7 * S + 0.30 * D)
        put("MoreGeo", 0.12 * U + 0.43 * G + 0.15 * S + 0.3 * D)
        put("MoreRaw", 0.42 * U + 0.13 * G + 0.15 * S + 0.3 * D)
        put("MoreSpec", 0.12 * U + 0.15 * G + 0.43 * S + 0.3 * D)
        put("OldRaw", 0.35 * U + 0.35 * G + 0.3 * D)
        put("Inv", 0.35 * S + 0.35 * G + 0.3 * D)
        put("AllQ", 0.6 * B + 0.3 * D + 0.1 * L)
        if rot:
            put("DOnly", D)
            put("EvenQ", 0.7 * B + 0.3 * dist(*c.split(c.v[:, PLACE])))
            idx = np.arange(36)
            for name, cols in [
                ("Floor", idx % 3 == 0),
                ("Mass", idx % 3 == 1),
                ("Depth", idx % 3 == 2),
                ("Ener", idx % 3 != 1),
                ("Rel", idx % 3 != 0),
                ("FloorMass", idx % 3 != 2),
                ("Gyro", idx % 12 >= 6),
                ("Acc", idx % 12 < 6),
                ("Vert", idx % 6 < 3),
                ("Horiz", idx % 6 >= 3),
                ("Fast", idx < 12),
                ("Mid", (idx >= 12) & (idx < 24)),
                ("Slow", idx >= 24),
                ("Gv", (idx % 12 >= 6) & (idx % 12 < 9)),
            ]:
                E = dist(*[x[:, cols] for x in views["D"]])
                put("D" + name, 0.7 * B + 0.3 * E)
        del views, U, G, S, D, L, B, H
    write(c, "delta", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ["train", "test"]:
        for t in ["raw3", "bridge"]:
            build(t, sys.argv[1])
    else:
        run(runbank)
