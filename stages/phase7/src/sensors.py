"""Perturb the sensor passband at training time. Measure matching drift on synchronized subsets."""

import numpy as np
import pandas as pd
import sys
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
from data import DATA, state
from prepare import RES
from spectrum import transform
from micro import encode, raw, restore, PLACE, div, signal, rms
from delta import delta
from paths import unpack
from base import TRACKS, execute, jobs_for
from primary import fields
from subjects import collect
from resample import features
from system6 import dist, svm
from repeat import training_flags
from core import balance
from tune import PROFILES
from time import perf_counter


def distort(x, kind):
    if kind == "Blur":
        return gaussian_filter1d(x, 0.8, axis=1, mode="reflect")
    if kind == "Sharp":
        return x + 0.75 * (x - gaussian_filter1d(x, 1.0, axis=1, mode="reflect"))
    if kind == "Polynomial":
        return savgol_filter(x, 5, 2, axis=1, mode="mirror")
    if kind == "Both":
        a = distort(x, "Sharp")
        a[::2] = distort(x[::2], "Blur")
        return a
    raise KeyError(kind)


def prepare(t):
    full = raw(t, "train")
    m = pd.read_csv(DATA / f"{t}_train.csv")
    ids = np.flatnonzero(m.y.isin([4, 5]))
    x = full[ids]
    r = Rotation.from_rotvec(
        np.random.default_rng(410).normal(size=(len(full), 3))[ids] * np.deg2rad([6, 12, 6])
    ).as_matrix()
    wave = (x.reshape(len(x), -1, 3) @ r.transpose(0, 2, 1)).reshape(x.shape)
    tab = {"index": ids}
    items = []
    for k in ["Original", "Blur", "Sharp", "Polynomial", "Both"]:
        u = x if k == "Original" else distort(x, k)
        for name, a in zip(["av", "ah", "gv", "gh"], signal(u)[1:]):
            vals = div(rms(np.diff(a, axis=1)), rms(a))
            for s in np.unique(m.subject):
                for c in [4, 5]:
                    keep = ((m.subject == s) & (m.y == c)).values[ids]
                    items.append(
                        dict(
                            track=t,
                            mode=k,
                            component=name,
                            subject=s,
                            label=c,
                            rough=np.median(vals[keep]),
                            amp=np.median(rms(a)[keep]),
                        )
                    )
        if k == "Original":
            continue
        w = distort(wave, k)
        v = np.vstack([encode(transform(b), b, delta)[0] for b in np.array_split(w, 14)])
        tab[k] = unpack(v)
    np.savez(DATA / f"{t}_distortion.npz", **tab)
    pd.DataFrame(items).to_csv(RES / f"{t}_scales.csv", index=False)
    print(t, "passband", len(x), flush=True)


def job(info):
    t, e = info
    f = state(t, e, "sensors")
    if f.exists():
        return
    st = perf_counter()
    c = fields(t, e)
    i = c.train
    out = {}
    b = c.v[i][:, PLACE]
    y, g = c.labels()
    w = balance(y, g) * (1 + np.tile(training_flags(c), 2))
    w /= w.mean()
    q = features(c.s[c.test], c.v[c.test][:, PLACE])
    with np.load(DATA / f"{t}_distortion.npz") as z:
        j = np.searchsorted(z["index"], i)
        assert np.array_equal(z["index"][j], i)
        for k in ["Original", "Blur", "Sharp", "Polynomial", "Both"]:
            if k == "Original":
                r, d = c.aug, b
            else:
                p = z[k][j]
                r, d = restore(p), p[:, PLACE]
            a = features(np.vstack((c.s[i], r)), np.vstack((b, d)))
            ds = [0, 0]
            tags = ["Quiet", "Split"]
            for it, (aa, qq) in enumerate(zip(a[:-1], q[:-1])):
                v = dist(aa, qq)
                for l, name in enumerate(tags):
                    ds[l] += PROFILES[name][it] * v
                del v
            for h, d in zip(tags, ds):
                out[k + h] = svm(d, y, g, 5, 0.05, w=w)
                out[k + h + "Soft"] = svm(d, y, g, 5, 0.05)
            del ds, d
    np.savez_compressed(f, index=c.test, **out)
    print(t, e, round(perf_counter() - st, 1), flush=True)


if __name__ == "__main__":
    for t in TRACKS:
        prepare(t)
    execute(job, jobs_for(["cv"]), int(sys.argv[1]))
    collect("sensors", "OriginalQuiet")
