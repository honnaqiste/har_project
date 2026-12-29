"""Angular texture features. One seven-scalar block at a time, never concatenated."""

from time import perf_counter
import sys
import numpy as np
from probes import quiet, mag, q, col, d, acf, rolling
from micro import raw, signal, div, rms
from data import DATA, state
from base import TRACKS, execute, jobs_for
from primary import fields, base_static
from subjects import collect
from system6 import dist, svm
from tune import PROFILES


def seven(w):
    _, av, ah, v, h = signal(w)

    def rough(k, measure, sign=1):
        def rel(z):
            return div(measure(d(z, k)), measure(z))

        return (
            div(div(measure(d(v, k)), measure(d(h, k))), div(measure(v), measure(h)))
            if sign
            else rel(v)
        )

    def l1(z):
        return mag(z).mean(1)

    def sub(z, k):
        return rolling(z, k)

    def clean(k, lag):
        vh = []
        for x in [v, h]:
            a = sub(x, k)
            b = sub(d(x, lag), k - lag)
            b = b[:, : a.shape[1]]
            vh.append(div(b, a))
        return div(*vh)

    def iq(z):
        return q(mag(z), 0.25)

    Q = [rough(k, quiet) for k in [1, 2, 3, 5, 8, 12, 18]]
    L = [rough(k, l1) for k in [1, 2, 3, 5, 8, 12, 18]]
    I = [rough(k, iq) for k in [1, 2, 3, 5, 8, 12, 18]]
    a = clean(25, 1)
    b = clean(25, 5)
    z = clean(40, 10)
    rn = [div(l1(d(x, 1)), l1(x)) for x in (av, ah, v, h)]
    out = {
        "RollMin": col(*Q),
        "RollL1": col(*L),
        "RollIQR": col(*I),
        "Fusion": col(Q[0], Q[3], Q[5], L[0], L[3], I[0], I[4]),
        "Calm": col(*[q(x, p) for x in (a, b, z) for p in [0.25, 0.75]], q(a)),
        "Lag": col(Q[0], L[0], I[0], *(acf(v, k) for k in [1, 3, 7, 15])),
        "Flex": col(*rn, div(rn[2], rn[3]), Q[0], Q[3]),
        "Texture": col(Q[0], Q[3], L[0], I[0], q(a), q(b), q(z)),
        "Tone": col(
            *(rough(k, quiet, 0) for k in [1, 3, 7]), *(rough(k, quiet) for k in [1, 3, 7, 15])
        ),
        "Contrast": col(
            *(rough(k, rms) for k in [1, 3, 7]), *(rough(k, quiet) for k in [1, 3, 7, 15])
        ),
        "Pitch": col(
            Q[0],
            L[0],
            I[0],
            q(a),
            div(rms(v), rms(h)),
            div(quiet(v), quiet(h)),
            div(iq(d(v, 10)), iq(d(h, 10))),
        ),
    }
    assert all(vals.shape == (len(w), 7) and np.isfinite(vals).all() for vals in out.values())
    return out


def build(t, part):
    w = raw(t, part)
    groups = [seven(w[i : i + 192]) for i in range(0, len(w), 192)]
    out = {k: np.vstack([a[k] for a in groups]) for k in groups[0]}
    if part == "train":
        with np.load(DATA / f"{t}_train_angles.npz") as z:
            for k in ["RollMin", "RollL1", "RollIQR"]:
                assert np.allclose(z[k], out[k])
    np.savez(DATA / f"{t}_{part}_still.npz", **out)
    print(t, part, "still", len(out), flush=True)


def get(c):
    def g(part):
        with np.load(DATA / f"{c.t}_{part}_still.npz") as z:
            return dict(z)

    a = g("train")
    if c.review:
        b = g("test")
        a = {k: np.vstack((a[k], b[k])) for k in a}
    return a


def job(info):
    t, e = info
    f = state(t, e, "stillcv")
    if f.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    a, b = base_static(c)
    y, g = c.labels()
    data = get(c)
    out = {}
    ds = [0, 0]
    names = ["Quiet", "Split"]
    for j, (x, z) in enumerate(zip(a[:6], b[:6])):
        k = dist(x, z)
        for i, n in enumerate(names):
            ds[i] += PROFILES[n][j] * k
    out["Quiet"] = svm(ds[0], y, g, 5, 0.05)
    base = 0.5 * ds[0] + 0.5 * ds[1]
    for tag, v in data.items():
        extra = dist(*c.split(v))
        for name, d, cost, gamma, r in [
            ("Q", ds[0], 5, 0.05, 0.12),
            ("S", ds[1], 3, 0.25, 0.20),
            ("Mid", base, 4, 0.12, 0.16),
            ("High", base, 4, 0.12, 0.32),
            ("Light", base, 4, 0.12, 0.055),
        ]:
            out[tag + name] = svm((1 - r) * d + r * extra, y, g, cost, gamma)
    np.savez_compressed(f, index=c.test, **out)
    print(t, e, len(out), round(perf_counter() - st, 2), flush=True)


if __name__ == "__main__":
    for t in TRACKS:
        build(t, sys.argv[1])
    if sys.argv[1] == "train":
        execute(job, jobs_for(["cv"]), int(sys.argv[2]))
        collect("stillcv")
