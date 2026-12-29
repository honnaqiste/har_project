"""Mechanism diagnostics and paired error distributions. These steps never choose a learner."""

import numpy as np
import pandas as pd
from collections import defaultdict
from prepare import RES
from data import FOLDS, state
from micro import raw, signal, rms, local, amplitudes, div
from analysis import conf, report, paired
from system6 import substitute


def measures(w):
    u, av, ah, gv, gh = signal(w)
    e = local(gv, 25)
    f = amplitudes(gv)
    return pd.DataFrame(
        dict(
            rms=rms(gv),
            diff=div(rms(np.diff(gv, axis=1)), rms(gv)),
            high_low=div(np.sqrt(f[:, 19:46].sum(1)), np.sqrt(f[:, 1:19].sum(1))),
            floor=np.quantile(e, 0.25, axis=1),
            peak=div(e.max(1), e.mean(1)),
            angular_ratio=div(rms(gv), rms(gh)),
            tilt=np.rad2deg(np.arccos(np.clip(u[:, 0, 0], -1, 1))),
        )
    )


def describe(t, s, tables):
    a = pd.read_csv(RES / f"{t}_{s}_windows.csv")
    split = "train" if s == "cv" else "test"
    i = np.flatnonzero(a.y.isin([4, 5]))
    w = raw(t, split)
    d = measures(w[i])
    b = a.iloc[i][
        [
            "row",
            "subject",
            "fold",
            "y",
            "VFlat",
            "Spectrum",
            "VNested",
            "Quartet",
            "Compact",
            "Nested",
        ]
    ].reset_index(drop=True)
    tab = pd.concat([b, d], axis=1)
    tab["change"] = np.select(
        [
            (tab.Spectrum != tab.y) & (tab.Quartet == tab.y),
            (tab.Spectrum == tab.y) & (tab.Quartet != tab.y),
            (tab.Spectrum != tab.y) & (tab.Quartet != tab.y),
        ],
        ["fixed", "added", "shared"],
        default="unchanged",
    )
    tab.to_csv(RES / f"{t}_{s}_static.csv", index=False)
    for k in d:
        p = tab.groupby(["subject", "y"])[k].median().unstack()
        tables["signal"].append(
            dict(
                track=t,
                split=s,
                feature=k,
                n=len(p),
                up=(p[5] > p[4]).sum(),
                sit=tab.loc[tab.y == 4, k].median(),
                stand=tab.loc[tab.y == 5, k].median(),
                sit_median=p[4].median(),
                stand_median=p[5].median(),
                paired_median=(p[5] - p[4]).median(),
            )
        )
        for g, x in p.iterrows():
            tables["signals_by_person"].append(
                dict(track=t, split=s, feature=k, subject=g, sit=x[4], stand=x[5])
            )
    if t == "raw3":
        data = a.iloc[i].copy()
        key = ["subject", "experiment", "segment_start", "y"]
        end = data.groupby(key).offset_index.transform("max")
        data["edge"] = (data.offset_index == 0) | (data.offset_index == end)
        for k in ["VFlat", "Spectrum", "VNested", "Quartet", "Compact", "Nested"]:
            for label, sub in [("interior", data.loc[~data.edge]), ("edge", data.loc[data.edge])]:
                err = (sub[k] != sub.y).sum()
                tables["boundary"].append(
                    dict(
                        split=s,
                        model=k,
                        where=label,
                        n=len(sub),
                        errors=err,
                        acc=1 - err / len(sub),
                    )
                )
            data[k] = (data[k] != data.y).astype(int)
        data["n"] = 1
        out = data.groupby(key, as_index=False)[
            ["n", "VFlat", "Spectrum", "VNested", "Quartet", "Compact", "Nested"]
        ].sum()
        out.to_csv(RES / f"{t}_{s}_segments.csv", index=False)
    for k in ["VFlat", "Spectrum", "VNested", "Quartet", "Compact", "Nested"]:
        g = a.subject.values
        h = a[k].values - 1
        y = a.y.values - 1
        c = conf(y, h, g)
        N = c.sum((1, 2))
        E = N - np.trace(c, axis1=1, axis2=2)
        ns = len(N)
        weights = np.random.default_rng(236061).multinomial(ns, [1 / ns] * ns, size=20000)
        vals = 1 - (weights @ E) / (weights @ N)
        lo, hi = np.quantile(vals, [0.025, 0.975])
        tables["accuracy_interval"].append(dict(track=t, split=s, model=k, lo=lo, hi=hi))
    if s == "cv":
        y = a.y.values - 1
        g = a.subject.values
        h = a[["row", "subject", "fold", "y", "Spectrum", "Quartet"]].copy()
        for fold in FOLDS:
            with (
                np.load(state(t, str(fold), "route0")) as ref,
                np.load(state(t, str(fold), "knock")) as z,
            ):
                idx = ref["index"]
                assert np.array_equal(z["index"], idx)
                for k in z.files:
                    if k != "index":
                        h.loc[idx, k] = substitute(ref["p"], z[k]).argmax(1) + 1
        h = h.astype(int)
        assert np.array_equal(h.FullCheck, h.Quartet)
        h.to_csv(RES / f"{t}_knockouts.csv", index=False)
        for k in list(h.columns[4:]):
            v = h[k].values - 1
            tables["mechanism"].append(
                dict(
                    track=t,
                    model=k,
                    **report(conf(y, v, g)),
                    **{
                        "regressed": int(((v != y) & (a.Quartet == a.y)).sum()),
                        "recovered": int(((v == y) & (a.Quartet != a.y)).sum()),
                    },
                )
            )
        for fold in [0, *FOLDS]:
            if fold == 0:
                continue
            ids = a.fold.values == fold
            with np.load(state(t, str(fold), "first")) as old:
                assert np.array_equal(old["index"], np.flatnonzero(ids))
        rep = pd.read_csv(RES / f"{t}_repeated.csv")
        for check, view in rep.groupby("check"):
            tables["repeated_pairs"].append(
                dict(
                    track=t,
                    check=check,
                    **paired(y, view.Quartet.values - 1, g, view.Spectrum.values - 1, weights),
                )
            )
        # Shapley allocation of the 8 factorial outcomes, in net error counts.
        n = pd.read_csv(RES / f"{t}_cv_all.csv")
        from itertools import permutations
        from math import factorial

        counts = {
            k: int((n[k or "Rebuilt"] != a.y).sum())
            for k in ["", "A", "B", "C", "AB", "BC", "AC", "ABC"]
        }
        for name in "ABC":
            delta = []
            for p in permutations("ABC"):
                prev = "".join(sorted(p[: p.index(name)]))
                delta.append(counts[prev] - counts["".join(sorted(prev + name))])
            tables["factorial"].append(
                dict(
                    track=t,
                    block=name,
                    shapley=sum(delta) / factorial(3),
                    low=min(delta),
                    high=max(delta),
                )
            )
        v = tab[tab.change != "unchanged"]
        print(t, "changed or shared", v.change.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    logs = defaultdict(list)
    for t in ["raw3", "bridge"]:
        for s in ["cv", "review"]:
            describe(t, s, logs)
    for name, items in logs.items():
        pd.DataFrame(items).to_csv(RES / (name + ".csv"), index=False)
