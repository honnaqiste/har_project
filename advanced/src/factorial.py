"""Two kernels x four fixed 561-dimensional inputs. No cross-fold preprocessing."""

from pathlib import Path
from itertools import product
import sys
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from train import meta
from prepare import DATA

VIEWS = {"Base": "", "S561": "_spec", "Q561": "_Q", "Flex561": "_flex"}
KERNELS = ["linear", "rbf"]


def fit(t):
    m = meta(t, "train")
    out = m[["row", "subject", "fold", "y"]].copy()
    for v, suffix in VIEWS.items():
        x = np.load(DATA / f"{t}_train{suffix}.npy")
        for k in KERNELS:
            pred = np.zeros(len(m), int)
            for f in range(1, 6):
                test = m.fold.values == f
                assert set(m.subject[test]).isdisjoint(m.subject[~test])
                model = make_pipeline(StandardScaler(), SVC(kernel=k, C=5, gamma="scale"))
                pred[test] = model.fit(x[~test], m.y[~test]).predict(x[test])
            out[f"{v}_{k}"] = pred
            print(t, v, k, (m.y != pred).sum(), flush=True)
    out.insert(0, "track", t)
    return out


def summarize(frame, out):
    stats = []
    diff = []
    for t, g in frame.groupby("track", sort=False):
        y = g.y.to_numpy()
        groups = [x.to_numpy() for x in g.reset_index(drop=True).groupby("subject").groups.values()]
        rng = np.random.default_rng(20261227)
        sel = rng.integers(0, len(groups), (20000, len(groups)))
        denom = np.array(list(map(len, groups)))[sel].sum(1)
        for v, k in product(VIEWS, KERNELS):
            p = g[f"{v}_{k}"].to_numpy()
            assert len(set(p)) == 6 and min(p) == 1 and max(p) == 6
            err = p != y
            stats.append(
                dict(
                    track=t,
                    view=v,
                    kernel=k,
                    n=len(y),
                    errors=err.sum(),
                    accuracy=1 - err.mean(),
                    person_f1=np.mean([f1_score(y[i], p[i], average="macro") for i in groups]),
                    sitstand=((y + p == 9) & np.isin(y, [4, 5]) & err).sum(),
                    dynamic=((y <= 3) & err).sum(),
                )
            )
            anchors = []
            if k == "rbf":
                anchors.append(f"{v}_linear")
            if v != "Base":
                anchors.append(f"Base_{k}")
            if v in ["Flex561", "Q561"]:
                anchors.append(f"S561_{k}")
            if v == "Flex561":
                anchors.append(f"Q561_{k}")
            for src in anchors:
                bl = g[src].to_numpy() != y
                net = bl.astype(int) - err.astype(int)
                d = np.array([net[i].sum() for i in groups])
                low, high = np.quantile(100 * d[sel].sum(1) / denom, [0.025, 0.975])
                diff.append(
                    dict(
                        track=t,
                        ref=src,
                        new=f"{v}_{k}",
                        corrected=(net == 1).sum(),
                        introduced=(net == -1).sum(),
                        up=(d > 0).sum(),
                        down=(d < 0).sum(),
                        delta_pp=net.mean() * 100,
                        low=low,
                        high=high,
                    )
                )
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(diff).to_csv(out / "pairs.csv", index=False)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    w = pd.concat([fit(t) for t in ["raw3", "bridge"]])
    w.to_csv(out / "windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summarize(w, out)
