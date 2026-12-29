"""Development-only marginal checks. Each row summarizes a single scalar."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from data import DATA
from prepare import RES
from base import TRACKS


def analyze(t):
    m = pd.read_csv(DATA / f"{t}_train.csv")
    ok = m.y.isin([4, 5]).values
    y = m.y.values[ok]
    g = m.subject.values[ok]

    def score(x):
        rank = rankdata(x, axis=0, method="average")
        diff = rank[y == 4].mean(0) - rank[y == 5].mean(0)
        orient = np.where(diff > 0, 1, -1)
        within = []
        across = []
        for a in np.unique(g):
            i = g == a
            b = rankdata(x[i], axis=0, method="average")
            within.append((b[y[i] == 4].mean(0) - b[y[i] == 5].mean(0)) * orient / i.sum())
            across.append(
                (np.stack([rank[i & (y == 4)].mean(0), rank[i & (y == 5)].mean(0)]) - rank.mean(0))
                * orient
                / len(x)
                + 0.5
            )
        a = np.array(across)
        z = a[:, 0] - a[:, 1]
        return dict(
            AUC=0.5 + abs(diff) / len(x),
            consistent=(z > 0).sum(0),
            bottom=np.quantile(z, 0.15, axis=0),
            within=0.5 + np.mean(within, axis=0),
            **{f"S{j}_sit": a[k, 0] for k, j in enumerate(np.unique(g)) if j in [5, 6, 7]},
            **{f"S{j}_stand": a[k, 1] for k, j in enumerate(np.unique(g)) if j in [5, 6, 7]},
        )

    rows = []

    def add(x, names):
        rows.append(pd.DataFrame(dict(track=t, name=names, **score(x[ok]))))

    add(np.load(DATA / f"{t}_train_Q.npy"), pd.read_csv(RES / f"{t}_train_slots.csv").Q561.tolist())
    with np.load(DATA / f"{t}_train_probes.npz") as z:
        for key in z:
            if key[0] == "s":
                a = z[key]
                add(a, [key + "_" + str(i) for i in range(a.shape[1])])
    return pd.concat(rows, ignore_index=True)


if __name__ == "__main__":
    a = pd.concat([analyze(t) for t in TRACKS], ignore_index=True)
    a.to_csv(RES / "marginal.csv", index=False)
    for t in TRACKS:
        z = a[(a.track == t) & a.name.str.startswith("s")]
        print(
            t,
            z.nlargest(6, "AUC")[
                ["name", "AUC", "consistent", "bottom", "S5_stand", "S6_sit", "S7_sit", "S7_stand"]
            ].round(3),
        )
