"""Refit the locked Flex_Far. No prior model, target scores or tuning tables needed."""

from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import sys
import numpy as np
import pandas as pd
from prepare import ROOT, DATA
from paths import unpack, SPARE
from micro import restore
from alternate import modified
from fit7 import dynamic_fit
from station import base_fit, angular_fit
from serve7 import Predictor

FOLDS = "12345"
FITS = list(FOLDS) + ["".join(k) for k in combinations(FOLDS, 2)] + ["0"]


def meta(t, split):
    m = pd.read_csv(DATA / f"{t}_{split}.csv")
    mapping = pd.read_csv(ROOT / "inputs" / "subject_folds.csv").set_index("subject").fold
    if split == "train":
        m["fold"] = m.subject.map(mapping).astype(int)
        if set(m.subject) != set(mapping.index) or set(m.fold) != set(range(1, 6)):
            raise ValueError("fold map")
    else:
        if set(m.subject) & set(mapping.index):
            raise ValueError("participant overlap")
        m["fold"] = 0
    return m


class FitContext:
    """This object only stores the training records for one exclusion set."""

    def __init__(self, t, x, idx, m):
        self.y = m.y.to_numpy()[idx] - 1
        self.g = m.subject.to_numpy()[idx]
        self.tr = np.ones(len(idx), bool)
        self.v = unpack(x)
        self.s = restore(self.v)
        self.train = np.flatnonzero(np.isin(self.y, [3, 4]))
        self.test = np.empty(0, dtype=int)
        self.Y = self.y[self.train] - 3
        self.G = self.g[self.train]
        self.rot, self.pt = [
            np.load(DATA / f"{t}_{key}.npy", mmap_mode="r")[idx] for key in ("augment", "pitch")
        ]
        self.aug = modified(self.s[self.train], self.rot[self.train])

    def labels(self):
        return np.tile(self.Y, 2), np.tile(self.G, 2)

    def split(self, a, aug=None):
        u = a[self.train]
        return np.vstack((u, aug if aug is not None else u)), a[self.test]


def one(job):
    start = monotonic()
    t, e = job
    m = meta(t, "train")
    excluded = m.fold.isin(list(map(int, e))).to_numpy()
    idx = np.flatnonzero(~excluded)
    x = np.load(DATA / f"{t}_train_flex.npy")
    if e == "0":
        z = np.load(DATA / f"{t}_test_flex.npy")
        target = meta(t, "test")
    else:
        z = x[excluded]
        target = m.loc[excluded]
    u = x[idx]
    c = FitContext(t, u, idx, m)
    if set(c.g) & set(target.subject):
        raise RuntimeError("train/target overlap")
    model = Predictor.__new__(Predictor)
    model.gait = dynamic_fit(c, u[:, SPARE[7:]])
    model.still = {}
    d = base_fit(c, model.still)
    model.still.update(angular_fit(c, d, u[:, SPARE[:7]], ["Far"]))
    del d
    p = np.vstack([model.scores(z[i : i + 192]) for i in range(0, len(z), 192)])
    if len(e) == 1:
        folder = ROOT / "models" / e
        folder.mkdir(parents=True, exist_ok=True)
        for suffix, state in [("gait", model.gait), ("static", model.still)]:
            np.savez_compressed(folder / f"{t}_{suffix}.npz", **state)
        replay = Predictor(t, folder)
        q = np.vstack([replay.scores(z[i : i + 128]) for i in range(0, len(z), 128)])
        np.testing.assert_allclose(p, q, atol=2e-6, rtol=1e-5)
        np.testing.assert_array_equal(p.argmax(1), q.argmax(1))
    dest = ROOT / "scores"
    dest.mkdir(exist_ok=True)
    np.savez_compressed(
        dest / f"{t}_{e}.npz",
        score=p,
        train=np.unique(c.g),
        row=target.row.to_numpy(),
        subject=target.subject.to_numpy(),
        fold=target.fold.to_numpy(),
        y=target.y.to_numpy(),
    )
    print(
        t,
        e,
        len(idx),
        len(p),
        "errors",
        int((p.argmax(1) + 1 != target.y).sum()),
        round(monotonic() - start, 2),
        flush=True,
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=int(sys.argv[1])) as pool:
        list(
            pool.map(
                one,
                [
                    (t, e)
                    for t in ("raw3", "bridge")
                    for e in (sys.argv[2:] or (list("012345") + FITS[5:-1]))
                ],
            )
        )
