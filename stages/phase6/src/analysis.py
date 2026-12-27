"""Reconstruct out-of-person predictions and paired descriptive uncertainty."""

from collections import defaultdict
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from data import state, matrix, FOLDS
from prepare import ROOT, RES, LABELS
from selection import bank, verify
from system6 import substitute
from repeat import FOUR

FOCUS = [
    "Final",
    "VFlat",
    "Spectrum",
    "VNested",
    "QFlat",
    "QSmooth",
    "ABC",
    "A",
    "B",
    "C",
    "AB",
    "AC",
    "BC",
    "OldHard2",
    "LocalHard2",
    "OldNested",
    "Gate",
    "Stack20",
    "LocalDRO",
    "RefMid",
    "RefSoft",
    "SplitSoft",
    *FOUR,
    "Octet",
    "Quartet",
    "Compact",
    "Nested",
]
REFERENCE = ["VFlat", "Spectrum", "VNested"]


def conf(y, h, g):
    a, ids = np.unique(g, return_inverse=True)
    return np.bincount(36 * ids + 6 * y + h, minlength=len(a) * 36).reshape(-1, 6, 6)


def stats(c):
    n = c.sum((-1, -2))
    diag = np.diagonal(c, axis1=-1, axis2=-2)
    q = c.sum(-2) + c.sum(-1)
    f = (2 * diag / np.maximum(1, q)).mean(-1)
    return n, n - diag.sum(-1), f


def report(c):
    a = c.sum(0)
    n, err, pooled = stats(a)
    size, e, ff = stats(c)
    dyn = int(a[:3, :].sum() - np.trace(a[:3, :3]))
    sitting, standing = a[3, 4], a[4, 3]
    ss = a[3:5].sum()
    return dict(
        n=n,
        errors=err,
        acc=1 - err / n,
        pooled=pooled,
        person=ff.mean(),
        worst=ff.min(),
        p_sd=ff.std(ddof=1) if len(c) > 1 else 0,
        above99=int((100 * e < size).sum()),
        limit=int((n - 1) // 100),
        dynamic=dyn,
        sit_to_stand=sitting,
        stand_to_sit=standing,
        sitstand=sitting + standing,
        other=err - dyn - sitting - standing,
        ss_n=ss,
        ss_acc=float((a[3, 3] + a[4, 4]) / ss) if ss else 0,
    )


def paired(y, h, g, b, w):
    n, e, ff = stats(conf(y, h, g))
    _, old, of = stats(conf(y, b, g))
    d = old - e
    f = ff - of
    sample = w @ d / (w @ n)
    fp = w @ f / len(n)
    lo, hi = np.quantile(sample, [0.025, 0.975])
    fl, fh = np.quantile(fp, [0.025, 0.975])
    fewer = (d > 0).sum()
    more = (d < 0).sum()
    gain = (d.sum() - d) / (n.sum() - n)
    return dict(
        delta=d.sum() / len(y),
        lo=lo,
        hi=hi,
        person=f.mean(),
        person_lo=fl,
        person_hi=fh,
        correct=int(((h == y) & (b != y)).sum()),
        hurt=int(((b == y) & (h != y)).sum()),
        both_wrong=int(((b != y) & (h != y)).sum()),
        net=d.sum(),
        relative=d.sum() / old.sum(),
        better=fewer,
        worse=more,
        tied=(d == 0).sum(),
        omit_low=gain.min(),
        omit_high=gain.max(),
        sign_p=binomtest(fewer, more + fewer).pvalue if more + fewer else 1.0,
    )


def predictions(t, s, checks):
    review = s == "review"
    lock = verify(t)
    _, m, y, g, f = matrix(t, review)
    old = pd.read_csv(ROOT / "inputs" / f"{t}_{s}_windows.csv")
    keep = (f == 0) if review else (f > 0)
    ix = np.flatnonzero(keep)
    for n in m:
        assert np.array_equal(old[n], m.loc[keep, n]), n
    results = {}
    sc = {}
    family = {}

    def add(k, a, h, tag):
        if k not in results:
            results[k] = np.full(len(f), -1, dtype=int)
            family[k] = tag
        assert np.all(results[k][a] == -1)
        if h.ndim == 2:
            if k in FOCUS:
                if k not in sc:
                    sc[k] = np.zeros((len(f), 6), "f")
                sc[k][a] = h
            h = h.argmax(1)
        results[k][a] = h

    for j in [0] if review else FOLDS:
        e = str(j)
        idx, p, z, fam = bank(t, e, True)
        assert np.array_equal(np.flatnonzero(f == j), idx)
        for k, v in z.items():
            add(k, idx, substitute(p, v), fam[k])
        for key, name in lock[e].items():
            add(key, idx, substitute(p, z[name]), "nested")
        with np.load(state(t, e, "refs")) as ref:
            assert np.array_equal(ref["index"], idx)
            for i, k in enumerate(["Spectrum", "VFlat"]):
                pred = ref[k]
                ne = int((pred.argmax(1) + 1 != old.loc[old.fold == j, k]).sum())
                assert not ne
                checks.append(
                    dict(
                        track=t,
                        split=s,
                        fold=j,
                        model=k,
                        n=len(idx),
                        mismatch=ne,
                        max_score_diff=ref["drift"][i],
                    )
                )
                add(k, idx, pred, "p5")
        with np.load(state(t, e, "qflat")) as ref:
            assert np.array_equal(ref["index"], idx)
            add("QFlat", idx, ref["QFlat"], "single")
        with np.load(state(t, e, "singles")) as ref:
            assert np.array_equal(ref["index"], idx)
            for k in ref.files:
                if k != "index":
                    add(k, idx, ref[k] - 1, "single")
    with np.load(ROOT / "inputs" / f"{t}_{s}_scores.npz") as ref:
        for name in ["VNested", "Final"]:
            assert np.array_equal(ref[name].argmax(1) + 1, old[name])
            add(name, ix, ref[name], "p5" if name == "VNested" else "p4")
    assert all(((z[keep] >= 0) & (z[keep] < 6)).all() for z in results.values())
    meta = m.loc[keep].reset_index(drop=True)
    h = pd.DataFrame({k: z[keep] + 1 for k, z in results.items()})
    for name in ["Rebuilt", "ABC", "Quartet", "Compact", "Nested", "OldNested"]:
        assert np.all(h.loc[~h.Spectrum.isin([4, 5]), name] == h.Spectrum[~h.Spectrum.isin([4, 5])])
    assert np.array_equal(h.Spectrum, h.Rebuilt)
    if not review:
        for name, alt in [
            ("RefMid", "Probe_diff"),
            ("RefMid", "K_Delta"),
            ("SplitHard", "Lag_BaseStd"),
            ("RefSoft", "K_Soft"),
        ]:
            assert np.array_equal(h[name], h[alt]), name
    view = pd.concat((meta, h[FOCUS]), axis=1)
    key = f"{t}_{s}"
    view.to_csv(RES / f"{key}_windows.csv", index=False)
    err = (
        view[REFERENCE + ["Quartet", "Compact", "Nested", "ABC"]].values != view.y.values[:, None]
    ).any(1)
    view[err].to_csv(RES / f"{key}_errors.csv", index=False)
    h.to_csv(RES / f"{key}_all.csv", index=False)
    np.savez_compressed(RES / f"{key}_scores.npz", **{k: v[keep] for k, v in sc.items()})
    return meta, h, family


def add_tables(t, s, m, h, family, tables):
    n = len(m)
    g = m.subject.values
    y = m.y.values - 1
    ids = np.unique(g)
    weights = np.random.default_rng(236061).multinomial(
        len(ids), [1 / len(ids)] * len(ids), size=20000
    )
    for k in h:
        r = dict(track=t, split=s, model=k)
        p = h[k].to_numpy() - 1
        c = conf(y, p, g)
        tables["summary"].append(dict(**r, family=family[k], **report(c)))
        if k not in FOCUS:
            continue
        a = c.sum(0)
        for j, label in enumerate(LABELS):
            b = a[j, j]
            nr = a[j].sum()
            nc = a[:, j].sum()
            tables["classes"].append(
                dict(
                    **r,
                    label=label,
                    n=nr,
                    precision=b / max(1, nc),
                    recall=b / max(1, nr),
                    f1=2 * b / max(1, nr + nc),
                    **{"h" + str(i + 1): z for i, z in enumerate(a[j])},
                )
            )
        for sid, mat in zip(ids, c):
            tables["people"].append(dict(**r, subject=sid, **report(mat[None])))
        for j in sorted(m.fold.unique()):
            b = m.fold.values == j
            tables["folds"].append(dict(**r, fold=j, **report(conf(y[b], p[b], g[b]))))
        for b in REFERENCE + ["Final"]:
            if k != b:
                tables["pairs"].append(
                    dict(**r, baseline=b, **paired(y, p, g, h[b].values - 1, weights))
                )
        if t == "raw3":
            for parity in range(2):
                b = m.offset_index.to_numpy() % 2 == parity
                z = m.loc[b].sort_values(["experiment", "start0"])
                assert (z.groupby("experiment").start0.diff().dropna() >= 150).all()
                tables["nonoverlap"].append(
                    dict(**r, parity=parity, **report(conf(y[b], p[b], g[b])))
                )
    for b in REFERENCE:
        for k in ["Quartet", "Compact", "Nested"]:
            u = h[b].values - 1
            v = h[k].values - 1
            for what, a in [
                ("sit", y == 3),
                ("stand", y == 4),
                ("movement", y < 3),
                ("lying", y == 5),
            ]:
                tables["changes"].append(
                    dict(
                        track=t,
                        split=s,
                        model=k,
                        baseline=b,
                        activity=what,
                        n=a.sum(),
                        correct=((v == y) & (u != y) & a).sum(),
                        hurt=((v != y) & (u == y) & a).sum(),
                        shared_wrong=((v != y) & (u != y) & a).sum(),
                    )
                )
    assert len(m) == n


def stress(t, tables):
    p = RES / f"{t}_repeated.csv"
    ref = pd.read_csv(RES / f"{t}_cv_windows.csv")
    d = pd.read_csv(p)
    for k, part in d.groupby("check"):
        assert np.array_equal(ref[["row", "subject", "y"]], part[["row", "subject", "y"]])
        for name in ["Spectrum", *FOUR, "Quartet"]:
            if k == "seed410":
                assert np.array_equal(ref[name], part[name])
            tables["stress"].append(
                {
                    "track": t,
                    "check": k,
                    "model": name,
                    **report(conf(part.y.values - 1, part[name].values - 1, part.subject.values)),
                }
            )


def partitions(t, tables):
    _, m, y, g, f = matrix(t, True)
    for n in (1, 2, 3):
        for comb in list(combinations(FOLDS, n)) + ([(0,)] if n == 1 else []):
            e = "".join(map(str, comb))
            a = np.isin(f, comb)
            tr = ~a & (f > 0)
            with np.load(state(t, e, "route0")) as z:
                assert np.array_equal(z["index"], np.flatnonzero(a))
            assert not set(g[tr]) & set(g[a])
            tables["partitions"].append(
                dict(
                    track=t,
                    exclude="E" + e,
                    ntrain=tr.sum(),
                    nval=a.sum(),
                    train=" ".join(map(str, np.unique(g[tr]))),
                    val=" ".join(map(str, np.unique(g[a]))),
                )
            )


def main():
    tables = defaultdict(list)
    for t in ("raw3", "bridge"):
        for s in ("cv", "review"):
            m, h, f = predictions(t, s, tables["baseline"])
            print(
                t,
                s,
                len(h.columns),
                {
                    k: int((h[k] != m.y).sum())
                    for k in REFERENCE
                    + ["QFlat", "ABC", "B", "OldNested", "Quartet", "Compact", "Nested"]
                },
                flush=True,
            )
            add_tables(t, s, m, h, f, tables)
        partitions(t, tables)
        stress(t, tables)
    for k, rows in tables.items():
        pd.DataFrame(rows).to_csv(RES / (k + ".csv"), index=False)


if __name__ == "__main__":
    main()
