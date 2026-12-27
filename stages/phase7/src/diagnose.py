"""Fixed post-hoc error analysis. No values in these tables feed the classifiers."""

import pandas as pd
import numpy as np
from prepare import RES, DATA
from station import weighting
from primary import fields


def read(n):
    return pd.read_csv(RES / (n + ".csv"))


def main():
    records = []
    rows = []
    selected = []
    for t in ["raw3", "bridge"]:
        m = read(t + "_loso_windows")
        s = np.load(DATA / f"{t}_train_spec.npy")
        a = s[:, 40:43].copy()
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        with np.load(DATA / f"{t}_train_still.npz") as z:
            b = z["Flex"]
        v = m[["subject", "row", "y", "Quartet", "Flex", "change", "margin"]].copy()
        v["tilt"] = np.rad2deg(np.arcsin(np.clip(a[:, 1], -1, 1)))
        v["first_ratio"] = b[:, 4]
        v["calm1"] = b[:, 5]
        v["calm5"] = b[:, 6]
        c = fields(t, "0")
        y, g = c.labels()
        w = weighting(c, -1)
        v = v[v.y.isin([4, 5])]
        v.to_csv(RES / f"{t}_posture.csv", index=False)
        for subject, p in v.groupby("subject"):
            r = dict(
                track=t, subject=subject, weight=w[g == subject].sum() / len(w) * len(np.unique(g))
            )
            for col in ["tilt", "first_ratio", "calm1", "calm5", "margin"]:
                for k, j in [("sit", 4), ("stand", 5)]:
                    r[col + "_" + k] = p.loc[p.y == j, col].median()
            u, z = [np.median(a[p.index[p.y == j]], axis=0) for j in [4, 5]]
            r["gap"] = np.linalg.norm(u - z)
            r["degrees"] = np.degrees(
                np.arccos(np.clip(u @ z / (np.linalg.norm(u) * np.linalg.norm(z)), -1, 1))
            )
            records.append(r)
        for band, i in [("focus", m.subject.isin([5, 6, 7])), ("rest", ~m.subject.isin([5, 6, 7]))]:
            for name in ["QSmooth", "Quartet", "Flex", "Nested"]:
                for k in ["cv", "loso"]:
                    u = read(f"{t}_{k}_windows")[i]
                    j = u[name] != u.y
                    rows.append(
                        dict(
                            track=t,
                            split=k,
                            group=band,
                            model=name,
                            n=len(u),
                            errors=j.sum(),
                            acc=1 - j.mean(),
                            sit_stand=sum(j & (u.y == 4)),
                            stand_sit=sum(j & (u.y == 5)),
                            dynamic=sum(j & (u.y < 4)),
                        )
                    )
        for k in ["cv", "loso", "hard", "review"]:
            d = read(f"{t}_{k}_windows")
            for name, sub in d[d.y.isin([4, 5])].groupby(
                pd.cut(abs(d.margin), [-1, 0.1, 0.25, 0.5, 1, np.inf]), observed=True
            ):
                selected.append(
                    dict(
                        track=t,
                        split=k,
                        band=str(name),
                        n=len(sub),
                        errors=sum(sub.y != sub.Flex),
                        acc=np.mean(sub.y == sub.Flex),
                        s5_7=sum(sub.subject.isin([5, 6, 7])),
                    )
                )
    pd.DataFrame(records).to_csv(RES / "pose_gap.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "focus.csv", index=False)
    pd.DataFrame(selected).to_csv(RES / "margin.csv", index=False)
    x = read("alignment")
    assert np.array_equal(x["index"], np.arange(len(x)))
    for k in ["cv", "loso"]:
        a = read("raw3_" + k + "_windows").set_index("row").loc[x.rawrow]
        b = read("bridge_" + k + "_windows")
        assert np.array_equal(a[["subject", "y"]], b[["subject", "y"]]) and np.array_equal(
            b.row, x.row
        )
        for tag, z in [("raw", a), ("bridge", b)]:
            for name in ["Quartet", "Flex"]:
                x[f"{k}_{tag}_{name}"] = z[name].values
    x["close"] = x.credible & (x.offset.abs() <= 38) & (x.edge >= 0)
    x.to_csv(RES / "paired_sources.csv", index=False)
    print("time-aligned diagnostics", x.credible.sum(), x.close.sum(), x[x.close].rawrow.nunique())


if __name__ == "__main__":
    main()
