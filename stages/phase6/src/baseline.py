"""Re-estimate both fifth-stage reference learners; no previous predictions enter training."""

import numpy as np
import pandas as pd
from time import perf_counter
from core import standard
from data import DATA, matrix, masks, run, state
from plain import flat
from predict import fit_bank, predict
from alternate import modified
from prepare import ROOT


def base_arrays(t, e):
    X, m, y, g, f = matrix(t, e == "0")
    v = np.load(DATA / f"{t}_train_spec.npy")
    if e == "0":
        v = np.vstack((v, np.load(DATA / f"{t}_test_spec.npy")))
    tr, va = masks(f, g, e)
    ids = np.flatnonzero(tr)
    r, p = [np.load(DATA / f"{t}_{name}.npy", mmap_mode="r")[ids] for name in ("augment", "pitch")]
    return v, m, y, g, f, tr, va, r, p


def fit(a):
    t, e, refresh = a
    path = state(t, e, "refs")
    if path.exists() and not refresh:
        return
    start = perf_counter()
    v, m, y, g, f, tr, va, r, p = base_arrays(t, e)
    model = fit_bank(v[tr], y[tr], g[tr], r, p)
    z = predict(model, v[va])
    if e == "0":
        np.savez_compressed(ROOT / "models" / (t + "_spectrum.npz"), **model)
    u = np.vstack((v[tr], modified(v[tr], r)))
    h = flat(*standard(u, v[va]), np.tile(y[tr], 2), np.tile(g[tr], 2))
    split = "review" if e == "0" else "cv"
    old = pd.read_csv(ROOT / "inputs" / f"{t}_{split}_windows.csv")
    idx = (old.fold == int(e)).to_numpy()
    for k in ["row", "subject", "y", "fold"]:
        assert np.array_equal(m.loc[va, k].to_numpy(), old.loc[idx, k].to_numpy())
    drift = []
    with np.load(ROOT / "inputs" / f"{t}_{split}_scores.npz") as scores:
        for key, L in [("Spectrum", z), ("VFlat", h)]:
            mismatch = (L.argmax(1) + 1 != old.loc[idx, key].values).sum()
            drift.append(np.max(np.abs(L - scores[key][idx])))
            print(
                t, e, key, len(z), mismatch, drift[-1], round(perf_counter() - start, 1), flush=True
            )
            assert not mismatch
    np.savez_compressed(path, index=np.flatnonzero(va), Spectrum=z, VFlat=h, drift=drift)


if __name__ == "__main__":
    run(fit)
