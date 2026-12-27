"""Post-lock measurement-error sensitivity on 21 development people, with no tuning."""

from time import perf_counter
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from system6 import Context, dist, svm, substitute
from prepare import RES
from serve import encode
from predict import predict, fit_bank
from core import balance
from resample import train_data, features
from tune import PROFILES
from micro import PLACE, raw, restore
from domain import inner_margins
from selection import train_scores, choose
from data import FOLDS

LEVELS = [(0, 0)] + [(s, v) for s in (1601, 1602, 1603) for v in (1, 3, 6)]


def unit_noise(m, s):
    # Consistent noise in all overlapping views of the same physical sample.
    z = np.zeros((len(m), 150, 3))
    for key, sub in m.groupby("experiment"):
        noise = np.random.default_rng([s, int(key)]).normal(size=(int(sub.stop0.max()), 3))
        i = sub.start0.values[:, None] + np.arange(150)
        z[sub.index] = noise[i]
    return z


def predict_noise(fold):
    start = perf_counter()
    t = "raw3"
    c = Context(t, str(fold), "Q")
    j = np.flatnonzero(c.tr)
    f = c.m.loc[c.test, ["row", "y", "subject", "experiment", "start0", "stop0"]].reset_index(
        drop=True
    )
    v = raw(t, "train")[c.test].copy()
    x = [c.v[c.test]]
    for seed, key in LEVELS[1:]:
        u = v.copy()
        u[:, :, 3:] += unit_noise(f, seed) * key / 1000
        x.append(np.vstack([encode(u[i : i + 128]) for i in range(0, len(u), 128)]))
    z = np.vstack(x)
    base = restore(z)
    mod = fit_bank(c.s[j], c.y[j], c.g[j], c.rot[j], c.pt[j])
    p = np.vstack([predict(mod, base[i : i + 256]) for i in range(0, len(base), 256)])
    del mod
    q = features(base, z[:, PLACE])
    m, _ = inner_margins(c)
    bad = m[:, 2] * (1 - 2 * c.Y) < 0
    members = []
    for mode in ["base", "hybrid"]:
        s, d, y, g, h = train_data(c, mode, bad)
        a = features(s, d)
        for family in ["Split", "Quiet"]:
            weights = PROFILES[family]
            hard = mode == "base" or family == "Split"
            w = balance(y, g)
            if hard:
                w *= 1 + h
            gram = 0
            for i, weight in enumerate(weights):
                if weight:
                    gram += weight * dist(a[i], q[i])
            members.append(svm(gram, y, g, 5, 0.05, w=w / w.mean() if hard else None))
            del gram
    r = substitute(p, np.mean(members, axis=0))
    h = pd.concat([f.assign(seed=seed, mrad=val) for seed, val in LEVELS], ignore_index=True)
    h["Spectrum"] = p.argmax(1) + 1
    h["Quartet"] = r.argmax(1) + 1
    print("fold", fold, "finished in", round(perf_counter() - start, 2), flush=True)
    return h


def check_exclusion():
    rec = []
    for t in ["raw3", "bridge"]:
        c = Context(t, "1", "Q")
        for f in FOLDS:
            y = c.y.copy()
            y[c.f == f] = (y[c.f == f] + 1) % 6
            u = train_scores(t, f, c.y, c.g, c.f)
            v = train_scores(t, f, y, c.g, c.f)
            pd.testing.assert_frame_equal(u, v, check_exact=True)
            rec.append(
                dict(track=t, fold=f, labels=int((y != c.y).sum()), models=len(u), **choose(v))
            )
    pd.DataFrame(rec).to_csv(RES / "label_probe.csv", index=False)


if __name__ == "__main__":
    check_exclusion()
    with ProcessPoolExecutor(min(2, int(sys.argv[1]))) as p:
        d = pd.concat(p.map(predict_noise, FOLDS), ignore_index=True).sort_values(
            ["seed", "mrad", "row"]
        )
    base = pd.read_csv(RES / "raw3_cv_windows.csv")
    records = []
    for (seed, k), h in d.groupby(["seed", "mrad"]):
        assert np.array_equal(base[["row", "subject", "y"]], h[["row", "subject", "y"]])
        for name in ["Spectrum", "Quartet"]:
            if k == 0:
                assert np.array_equal(h[name], base[name])
            records.append(
                dict(
                    model=name,
                    seed=seed,
                    mrad=k,
                    n=len(h),
                    errors=(h.y != h[name]).sum(),
                    sitstand=(((h.y == 4) & (h[name] == 5)) | ((h.y == 5) & (h[name] == 4))).sum(),
                    flips=(h[name].values != base[name].values).sum(),
                    acc=(h.y == h[name]).mean(),
                )
            )
    df = pd.DataFrame(records)
    print(df)
    df.to_csv(RES / "noise.csv", index=False)
    d.to_csv(RES / "noise_windows.csv", index=False)
