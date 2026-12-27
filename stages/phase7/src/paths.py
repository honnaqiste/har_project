"""One-window feature contract. No participant- or sequence-dependent computations."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from micro import PLACE, restore, raw, signal, local, rms, div, transform
from delta import delta
from spectrum import SLOTS
from prepare import RES, DATA
from data import state
import pandas as pd
import sys

GROUPS = np.array(SLOTS).reshape(3, 23)
FREE = np.r_[200, 213, 226, 239, 252, GROUPS[:, 21]]
SPARE = np.r_[FREE, PLACE[-3:]]
assert len(set(SPARE)) == 11 and not set(FREE) & set(PLACE)


def unpack(x):
    if x.ndim != 2 or x.shape[1] != 561 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("finite N x 561 required")
    v = x.copy()
    for i, k in zip([0, 40, 80, 120, 160], FREE[:5]):
        v[:, k] = np.sqrt(np.maximum(0, (x[:, i : i + 6] ** 2).sum(1) - x[:, k + 1] ** 2))
    for j in GROUPS:
        v[:, j[21]] = x[:, j[17]] * x[:, j[1]] / np.maximum(x[:, j[5]], 1e-15)
    v[:, PLACE[-3:]] = 0
    return v


def pack(q, other):
    assert other.shape == (len(q), 11)
    x = q.copy()
    x[:, SPARE] = other
    return x


def direction(a, b):
    # Signed area of a closed normalized projection path.
    y = (a * np.roll(b, -1, axis=1) - b * np.roll(a, -1, axis=1)).mean(1)
    return div(y, 2 * np.sqrt((a * a).mean(1) * (b * b).mean(1)))


def gait(v, h):
    n = len(v)
    ks = np.arange(17, 46)
    corr = []
    for k in ks:
        a = v[:, :-k]
        b = v[:, k:]
        corr.append(div((a * b).sum(1), np.sqrt((a * a).sum(1) * (b * b).sum(1))))
    p = np.stack(corr, axis=1)
    lag = ks[p.argmax(1)]
    z = np.exp((-2j * np.pi) * np.arange(150)[None, :] / lag[:, None]) * np.hanning(150)
    x = (v * z).sum(1)
    t = ((h - h.mean(1, keepdims=True)) * z).sum(1)
    x2 = (v * z * np.exp((-2j * np.pi) * np.arange(150)[None, :] / lag[:, None])).sum(1)
    return np.column_stack(
        [lag, p.max(1), div(abs(x2), abs(x)), div((x * t.conj()).real, abs(x) * abs(t))]
    )


def compass(w):
    u, av, ah, gv, gh = signal(w)
    values = []
    for sigma in [0.6, 1.5, 3.0]:
        z = gaussian_filter1d(gv, sigma, axis=1, mode="reflect")
        values.append(div(rms(np.diff(z, axis=1)), rms(z)))
    a = local(gv, 15)
    e = a**2
    values.extend(
        [
            np.sort(a, axis=1)[:, :5].mean(1),
            div(e @ np.linspace(-1, 1, 10), e.sum(1)),
            div(e.max(1), e.sum(1)),
            direction(av[:, :, 0], gv[:, :, 0]),
        ]
    )
    return np.column_stack([*values, gait(av[:, :, 0], np.linalg.norm(gh, axis=2))])


def build(t, split):
    q = np.load(DATA / f"{t}_{split}_Q.npy")
    w = raw(t, split)
    z = np.vstack([compass(w[i : i + 256]) for i in range(0, len(q), 256)])
    r = pack(q, z)
    x = unpack(r)
    err = abs(q[:, FREE] - x[:, FREE]).max(0)
    assert err.max() < 1e-10 and np.allclose(restore(x), restore(q), atol=1e-10, rtol=1e-10)
    labels = pd.read_csv(RES / f"{t}_{split}_slots.csv")
    labels["Compass"] = labels.Q561
    labels.loc[SPARE, "Compass"] = [
        "sm06",
        "sm15",
        "sm30",
        "quiet",
        "time",
        "maxfrac",
        "area",
        "period",
        "corr",
        "harmonic",
        "phase",
    ]
    labels["recover_seven"] = np.nan
    labels.loc[FREE, "recover_seven"] = err
    labels.to_csv(RES / f"{t}_{split}_mapping.csv", index=False)
    np.save(DATA / f"{t}_{split}_compass.npy", r)
    print(t, split, "Compass", r.shape, err.max(), flush=True)


if __name__ == "__main__":
    for t in ["raw3", "bridge"]:
        build(t, sys.argv[1])
