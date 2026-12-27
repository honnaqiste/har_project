"""Post-hoc conditional ranking diagnosis on the 21-person development group only."""

import numpy as np
import pandas as pd
from prepare import RES
from micro import raw, signal, amplitudes


def main():
    d = pd.read_csv(RES / "raw3_cv_static.csv")
    rows = []
    for g, v in d.groupby("subject"):
        a = v[v.y == 4]
        b = v[v.y == 5]
        gap = np.abs(np.subtract.outer(b.tilt.values, a.tilt.values))
        for key, sign in [("rms", 1), ("diff", -1), ("floor", 1), ("high_low", -1), ("tilt", -1)]:
            score = sign * np.subtract.outer(b[key].values, a[key].values)
            prob = (score > 0) + 0.5 * (score == 0)
            for tol in [180, 5, 2, 1]:
                use = gap <= tol
                rows.append(
                    dict(
                        subject=g,
                        feature=key,
                        angle=tol,
                        pairs=int(use.sum()),
                        sit=int(use.any(0).sum()),
                        stand=int(use.any(1).sum()),
                        concordance=prob[use].mean() if use.any() else np.nan,
                    )
                )
    a = pd.DataFrame(rows)
    a.to_csv(RES / "matched_people.csv", index=False)
    u = (
        a.groupby(["feature", "angle"])
        .agg(
            n=("concordance", "count"),
            pairs=("pairs", "sum"),
            sit=("sit", "sum"),
            stand=("stand", "sum"),
            avg=("concordance", "mean"),
            median=("concordance", "median"),
            minimum=("concordance", "min"),
        )
        .reset_index()
    )
    u.to_csv(RES / "matched.csv", index=False)
    print(u.round(4).to_string(index=False))
    w = raw("raw3", "train")[d.row - 1]
    spec = amplitudes(signal(w)[3])[:, 1:]
    spec = spec / np.maximum(spec.sum(1, keepdims=True), 1e-30)
    rows = []
    for y in (4, 5):
        for key, k in [
            ("all", d.y == y),
            ("shared", (d.y == y) & (d.change == "shared")),
            ("added", (d.y == y) & (d.change == "added")),
            ("fixed", (d.y == y) & (d.change == "fixed")),
        ]:
            p = spec[k]
            for j in range(75):
                rows.append(
                    dict(
                        y=y,
                        change=key,
                        n=len(p),
                        freq=(j + 1) / 3,
                        mean=p[:, j].mean(),
                        median=np.median(p[:, j]),
                    )
                )
    pd.DataFrame(rows).to_csv(RES / "spectrum_profile.csv", index=False)


if __name__ == "__main__":
    main()
