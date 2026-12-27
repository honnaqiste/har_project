"""All end-to-end predictions; paired people and window-weighted statistics."""

import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from data import matrix, state
from prepare import ROOT, RES, TRACKS, LABELS
from choose import BANK, SIDE, read, menu, combine, collect, load_lock, FIXED, ALT
from mkl import NAMES

BASE = [
    "LGB",
    "FlatAug",
    "FlatAlign",
    "Final",
    "sCross",
    "sEqual",
    "sAllPairs",
    "sBestGroup",
    "sSparse",
    "sCleanCross",
    "dCross",
    "dEqual",
    "sR1g10",
    "Gate",
    "OnlyD",
    "OnlyS",
    "OldRoot",
    "Fixed",
    "Nested",
    "VBase",
    "VReg",
    "VOnlyD",
    "VOnlyS",
    "Spectrum",
    "VNested",
]
EXTRA = [
    "Cat",
    "CatRot",
    "XGB",
    "XGBRot",
    "MLP",
    "TabM",
    "TabMRot",
    "FT",
    "PFN48",
    "PFNSel",
    "VFlat",
    "VFlatMix",
]
FOCAL = [
    "FlatAlign",
    "FlatAug",
    "Final",
    "sCross",
    "Fixed",
    "Nested",
    "Spectrum",
    "VNested",
    "VFlat",
]


def models(a, f, lock):
    # Root sees only 492 unchanged columns. Each path consumes one 561-column input.
    out = {k: p for k, p in a.items() if p.shape[1] == 6 and k != "rS561"}
    for k, p in a.items():
        if k.startswith(("ab", "v")) or p.shape[1] == 6:
            continue
        out[k] = combine(a["Final"], p if p.shape[1] == 3 else None, p if p.shape[1] == 2 else None)
    root = a["rS561"]
    for alt, name, fixed, nested in [
        (False, "Fixed", FIXED, "Nested"),
        (True, "Spectrum", ALT, "VNested"),
    ]:
        d, s = menu(a, alt)
        dy, st = d[fixed[0]], s[fixed[1]]
        out[name] = combine(root, dy, st)
        z = np.empty_like(root)
        for i in np.unique(f):
            h = f == i
            selected = lock[str(i)][nested]
            z[h] = combine(root[h], d[selected["dynamic"]][h], s[selected["static"]][h])
        out[nested] = z
        if not alt:
            out["Gate"] = combine(root, a["dyn"], a["s"])
            out["OnlyD"] = combine(root, dy, a["s"])
            out["OnlyS"] = combine(root, a["dyn"], st)
            out["OldRoot"] = combine(a["LGB"], dy, st)
        else:
            out["VBase"] = combine(root, d["vDBase"], s["vSBase"])
            out["VReg"] = combine(root, d["vDBase"], s["vSBaseReg"])
            out["VOnlyD"] = combine(root, dy, s["vSBaseReg"])
            out["VOnlyS"] = combine(root, d["vDBase"], st)
            for k, p in s.items():
                out[k] = combine(root, dy, p)
            for k, p in d.items():
                out[k] = combine(root, p, st)
            for k in a:
                if k.startswith("abS"):
                    q = k[3:]
                    out["Block" + q] = combine(root, a["abD" + q], a[k])
    for k, p in out.items():
        assert (p >= 0).all() and np.allclose(p.sum(1), 1, atol=2e-6), k
    return out


def counts(y, h, g):
    u, i = np.unique(g, return_inverse=True)
    return np.bincount(36 * i + 6 * y + h, minlength=36 * len(u)).reshape(len(u), 6, 6)


def metrics(mat):
    n = mat.sum((-1, -2))
    diag = np.diagonal(mat, axis1=-2, axis2=-1)
    total = mat.sum(-1) + mat.sum(-2)
    macro = (2 * diag / np.maximum(1, total)).mean(-1)
    return diag.sum(-1) / n, macro, n - diag.sum(-1)


def report(y, h, g):
    cm = counts(y, h, g)
    ac, ma, e = metrics(cm.sum(0))
    a, b, c = metrics(cm)
    dyn = int(((h != y) & (y < 3)).sum())
    ss = int((((y == 3) & (h == 4)) | ((y == 4) & (h == 3))).sum())
    return dict(
        n=len(y),
        errors=e,
        acc=ac,
        pooled=ma,
        person=b.mean(),
        worst=b.min(),
        sd=b.std(ddof=1) if len(b) > 1 else 0.0,
        dynamic=dyn,
        sitstand=ss,
        other=e - dyn - ss,
        above98=(a > 0.98).sum(),
    )


def compare(y, g, h, b, weights):
    correct = (b != y) & (h == y)
    hurt = (h != y) & (b == y)
    ca, cb = [counts(y, p, g) for p in [h, b]]
    x, u, e = metrics(ca)
    z, v, q = metrics(cb)
    diff = q - e
    n = ca.sum((1, 2))
    boot = weights @ diff / (weights @ n)
    delta = u - v
    boost = weights @ delta / len(delta)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    a, c = np.quantile(boost, [0.025, 0.975])
    loo = (diff.sum() - diff) / (n.sum() - n)
    pos = int((diff > 0).sum())
    neg = int((diff < 0).sum())
    return dict(
        delta=diff.sum() / len(y),
        lo=lo,
        hi=hi,
        person=delta.mean(),
        person_lo=a,
        person_hi=c,
        correct=correct.sum(),
        hurt=hurt.sum(),
        both_wrong=((h != y) & (b != y)).sum(),
        relative=diff.sum() / q.sum(),
        better=pos,
        tied=len(n) - pos - neg,
        worse=neg,
        loo_min=loo.min(),
        loo_max=loo.max(),
        sign_p=binomtest(pos, pos + neg).pvalue if pos + neg else 1,
    )


def get(track, split, side=True):
    lock = load_lock(track)
    kinds = BANK + (SIDE if side else [])
    X, m, y, g, f = matrix(track, split == "review")
    if split == "cv":
        a, yy, gg, ff = collect(track, kinds=kinds)
        assert np.array_equal(y, yy) and np.array_equal(g, gg) and np.array_equal(f, ff)
    else:
        a = read(track, "0", kinds)
        i = a.pop("index")
        assert np.array_equal(i, np.where(f == 0)[0])
        m, y, g, f = m.iloc[i].reset_index(drop=True), y[i], g[i], f[i]
    out = models(a, f, lock)
    old = pd.read_csv(ROOT / f"inputs/{track}_{split}_p4.csv")
    for k in ("subject", "y", "row", "fold"):
        assert np.array_equal(old[k], m[k]), k
    for k in ["FlatAlign", "FlatAug", "Final", "LGB"]:
        assert np.array_equal(old[k], out[k].argmax(1) + 1), (k, track, split)
    return m, y, g, f, out


def run(track, split, side=True):
    m, y, g, f, out = get(track, split, side)
    key = f"{track}_{split}"
    ids = np.unique(g)
    w = np.random.default_rng(230524).multinomial(len(ids), [1 / len(ids)] * len(ids), size=20000)
    base = BASE + (EXTRA if side else [])
    pred = {k: p.argmax(1) for k, p in out.items()}
    hdf = pd.DataFrame({k: p + 1 for k, p in pred.items()})
    view = pd.concat([m, hdf[base]], axis=1)
    view.to_csv(RES / f"{key}_windows.csv", index=False)
    hdf.to_csv(RES / f"{key}_all.csv", index=False)
    mask = np.any(view[FOCAL[:8]].values != view.y.values[:, None], axis=1)
    view.loc[mask].to_csv(RES / f"{key}_errors.csv", index=False)
    np.savez_compressed(RES / f"{key}_scores.npz", **{k: out[k].astype("f") for k in base})
    tables = {
        k: []
        for k in [
            "summary",
            "classes",
            "people",
            "folds",
            "pairs",
            "nonoverlap",
            "kernel_weights",
            "learning",
            "pretrain",
        ]
    }
    for k, h in pred.items():
        row = dict(track=track, split=split, model=k)
        tables["summary"].append({**row, **report(y, h, g)})
        if k not in base:
            continue
        A = counts(y, h, g).sum(0)
        for j, name in enumerate(LABELS):
            d = A[j, j]
            npred = A[:, j].sum()
            r = A[j].sum()
            tables["classes"].append(
                dict(
                    **row,
                    label=name,
                    n=r,
                    precision=d / max(1, npred),
                    recall=d / max(1, r),
                    f1=2 * d / max(1, npred + r),
                    **{f"h{i + 1}": z for i, z in enumerate(A[j])},
                )
            )
        for group, label, item in [(g, "subject", "people"), (f, "fold", "folds")]:
            for u in np.unique(group):
                i = group == u
                tables[item].append({**row, label: u, **report(y[i], h[i], g[i])})
        for b in ["FlatAlign", "Final"] + (["FlatAug"] if track == "bridge" else []):
            if b != k:
                tables["pairs"].append(dict(**row, baseline=b, **compare(y, g, h, pred[b], w)))
        if track == "raw3":
            for j in (0, 1):
                i = m.offset_index.values % 2 == j
                z = m.loc[i].sort_values(["experiment", "start0"])
                assert (z.groupby("experiment").start0.diff().dropna() >= 150).all()
                tables["nonoverlap"].append({**row, "parity": j, **report(y[i], h[i], g[i])})
    for i in np.unique(f):
        with np.load(state(track, str(i), "coef")) as z:
            for k in z.files:
                for name, v in zip(NAMES, z[k]):
                    tables["kernel_weights"].append(
                        dict(track=track, split=split, fold=i, model=k, view=name, weight=v)
                    )
        if side:
            for kind in ["deep", "ft", "pfn", "sel"]:
                if kind not in SIDE:
                    continue
                a = json.loads(state(track, str(i), kind).with_suffix(".json").read_text())
                if kind in ["pfn", "sel"]:
                    tables["pretrain"].append(
                        dict(track=track, split=split, fold=i, method=kind, **a)
                    )
                else:
                    for k, b in a.items():
                        for j, v in enumerate(b["loss"]):
                            tables["learning"].append(
                                dict(
                                    track=track,
                                    split=split,
                                    fold=i,
                                    model=k,
                                    parameters=b["n"],
                                    epoch=j + 1,
                                    loss=v,
                                )
                            )
    print(key, [(k, int((pred[k] != y).sum())) for k in FOCAL if k in pred], flush=True)
    return tables


def stress():
    rows = []
    for name in ["loso", "seeds"]:
        z = pd.read_csv(RES / f"{name}.csv")
        y, g = z.y.values - 1, z.subject.values
        for k in z:
            if k in ["FlatAlign", "Final", "LGB"] or k.startswith(("Fixed", "Spectrum", "seed_")):
                h = z[k].values - 1
                rows.append(dict(check=name, model=k, **report(y, h, g)))
    pd.DataFrame(rows).to_csv(RES / "stress.csv", index=False)


def main():
    sets = [run(t, s) for t in TRACKS for s in ["cv", "review"]]
    for item in sets[0]:
        pd.DataFrame([row for d in sets for row in d[item]]).to_csv(
            RES / f"{item}.csv", index=False
        )
    stress()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        for t in sys.argv[1:]:
            z = run(t, "cv", False)
            pd.DataFrame(z["summary"]).to_csv(ROOT / "cache" / f"{t}_snapshot.csv", index=False)
