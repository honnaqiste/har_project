"""Refit with fresh, paired random perturbations. Evaluation always uses unmodified dev windows."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from predict import design
from advance import gatefit, weight
from data import matrix, DATA, FOLDS, state
from prepare import extract, RES
from models import balance, kernel
from selectors_har import combine, score

SEEDS = [(410, 659), (411, 660), (412, 661), (413, 662), (414, 663)]


def replicas(k):
    if k == 0:
        return np.load(DATA / "raw3_augment.npy"), np.load(DATA / "raw3_style.npz")["pitch"]
    s, t = SEEDS[k]
    w = np.load(DATA / "windows_train.npy")
    r = Rotation.from_rotvec(
        np.random.default_rng(s).normal(size=(len(w), 3)) * np.deg2rad([6, 12, 6])
    )
    p = Rotation.from_euler(
        "y", np.random.default_rng(t).choice([-1.0, 1.0], len(w)) * 15, degrees=True
    )

    def make(rot):
        z = (w.reshape(len(w), -1, 3) @ rot.as_matrix().transpose(0, 2, 1)).reshape(w.shape)
        return np.vstack([extract(z[i : i + 192])[0] for i in range(0, len(z), 192)])

    return make(r), make(p)


def repeat(k):
    X, m, y, g, f = matrix("raw3")
    r, p = replicas(k)
    h = np.empty_like(y)
    for e in FOLDS:
        tr, va = f != e, f == e
        assert set(g[tr]).isdisjoint(g[va])
        with np.load(state("raw3", str(e), "base")) as z:
            root = z["LGB"]
        w = weight(X[va], gatefit(X[tr & (y < 3)]))
        out = {}
        for key, rep in [("a", r), ("p", p), ("s", r)]:
            idx = tr & (((y >= 3) & (y < 5)) if key == "s" else (y < 3))
            yy = np.tile(y[idx], 2) - (3 if key == "s" else 0)
            gg = np.tile(g[idx], 2)
            params = {}
            a = design(np.vstack([X[idx], rep[idx]]), key, params, True, yy, gg)
            b = design(X[va], key, params)
            out[key] = kernel(a, b, yy, 5, 0.35, balance(yy, gg)).astype("float32").astype(float)
        h[va] = combine(root, out["p"] * (1 - w) + out["a"] * w, out["s"]).argmax(1)
    print("seed", k, (y != h).sum(), flush=True)
    return h


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    X, m, y, g, f = matrix("raw3")
    with ProcessPoolExecutor(max_workers=p.parse_args().workers) as pool:
        preds = list(pool.map(repeat, range(len(SEEDS))))
    assert np.array_equal(preds[0] + 1, pd.read_csv(RES / "raw3_cv_windows.csv").Final)
    stats = []
    for (a, b), h in zip(SEEDS, preds):
        stats.append(
            dict(
                multi=a,
                pitch=b,
                acc=np.mean(y == h),
                errors=(y != h).sum(),
                person=np.mean([score(y[g == u], h[g == u]) for u in np.unique(g)]),
                different=(h != preds[0]).sum(),
            )
        )
        m[f"seed_{a}_{b}"] = h + 1
    m.to_csv(RES / "sensitivity_windows.csv", index=False)
    pd.DataFrame(stats).to_csv(RES / "sensitivity.csv", index=False)
