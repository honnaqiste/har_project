"""Musculoskeletal motion cues measured within 3 seconds. Exploratory channel ratios."""

import numpy as np
import sys
from time import perf_counter
from scipy.ndimage import gaussian_filter1d
from micro import raw, signal, rms, div, PLACE
from probes import mag, quiet, col, d, q, rolling
from base import execute, jobs_for, TRACKS
from primary import fields
from data import state, DATA
from system6 import dist, svm
from tune import PROFILES
from resample import features
from subjects import collect


def angles(w):
    _, av, ah, v, h = signal(w)
    out = {}
    for tag, func in [
        ("IQR", lambda x: q(mag(x), 0.25)),
        ("MAD", lambda x: q(mag(x), 0.5)),
        ("RMS", rms),
        ("L1", lambda x: mag(x).mean(1)),
        ("Min", quiet),
    ]:

        def ratio(a, b):
            return div(func(a), func(b))

        out["Floor" + tag] = col(*(ratio(d(v, k), d(h, k)) for k in [1, 3, 5, 10, 15, 25, 40]))
        out["Roll" + tag] = col(
            *(div(ratio(d(v, k), d(h, k)), ratio(v, h)) for k in [1, 2, 3, 5, 8, 12, 18])
        )
    out["Rest"] = col(*(div(quiet(v, k), quiet(h, k)) for k in [6, 10, 15, 20, 25, 40, 50]))
    for k in [10, 20, 40]:
        a, b = rolling(v, k), rolling(h, k)
        out["Moving" + str(k)] = col(
            *(q(div(a, b), p) for p in [0.1, 0.25, 0.5, 0.75, 0.9]),
            div(q(a), q(b)),
            div(q(a, 0.2), q(b, 0.2)),
        )
    for tag, k in [("V", v), ("H", h)]:
        a = mag(d(k, 10))
        out["Profile" + tag] = col(
            *(div(q(a, p), q(a, 0.9)) for p in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75])
        )

    def lp(a, s):
        return gaussian_filter1d(a, s, axis=1, mode="reflect")

    out["Relative"] = col(
        *(div(rms(lp(v, s)), rms(lp(h, s))) for s in [0.3, 0.7, 1.2, 2.0, 3.0, 5.0, 7.0])
    )
    out["RelativeHP"] = col(
        *(div(rms(v - lp(v, s)), rms(h - lp(h, s))) for s in [0.3, 0.7, 1.2, 2.0, 3.0, 5.0, 7.0])
    )
    out["Mix"] = col(
        out["FloorIQR"][:, 3],
        out["RollL1"][:, 0],
        out["RollRMS"][:, 0],
        out["Rest"][:, 2],
        out["RollMin"][:, 0],
        out["FloorIQR"][:, 2],
        out["Moving20"][:, 2],
    )
    out["Sway"] = col(
        *(div(q(mag(d(v, k)), 0.25), q(mag(d(h, k)), 0.25)) for k in [5, 10, 20]),
        *(div(quiet(v, k), quiet(h, k)) for k in [10, 30]),
        div(quiet(d(v, 1)), quiet(v)),
        div(quiet(d(h, 1)), quiet(h)),
    )
    return out


def build(t, s="train"):
    w = raw(t, s)
    a = [angles(w[i : i + 256]) for i in range(0, len(w), 256)]
    v = {k: np.vstack([b[k] for b in a]) for k in a[0]}
    assert all(b.shape == (len(w), 7) and np.isfinite(b).all() for b in v.values())
    np.savez(DATA / f"{t}_{s}_angles.npz", **v)
    print(t, s, "angles", len(v), flush=True)


def run(info):
    t, e = info
    dst = state(t, e, "angles_cv")
    if dst.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    with np.load(DATA / f"{t}_train_angles.npz") as s:
        vals = dict(s)
    ids = c.train
    q = c.test
    a = features(c.s[ids], c.v[ids][:, PLACE])
    b = features(c.s[q], c.v[q][:, PLACE])
    opts = ["Quiet", "Split"]
    ds = [0, 0]
    for it, (x, z) in enumerate(zip(a[:-1], b[:-1])):
        d0 = dist(x, z)
        for i, k in enumerate(opts):
            ds[i] += PROFILES[k][it] * d0
    out = {}
    for i, k in enumerate(opts):
        out[k] = svm(ds[i], c.Y, c.G, 5, 0.05)
        for name, v in vals.items():
            d0 = dist(v[ids], v[q])
            for r in [0.03, 0.10, 0.25]:
                out[k + name + str(round(r * 100))] = svm(
                    (1 - r) * ds[i] + r * d0, c.Y, c.G, 5, 0.05
                )
    np.savez_compressed(dst, index=q, **out)
    print(t, e, round(perf_counter() - st, 1), flush=True)


if __name__ == "__main__":
    for t in TRACKS:
        build(t)
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
    collect("angles_cv")
