"""Nested selection from cached double-exclusion predictions, never from outer losses."""

from itertools import product, combinations
import numpy as np
import pandas as pd
import json
import sys
from prepare import ROOT, RES, writej, digest
from data import matrix, masks, state, FOLDS
from core import combine

BANK = ["ref", "multi", "static", "dynamic", "pro", "phys", "alt"]
SIDE = ["trees", "deep", "ft", "pfn", "sel", "plain", "ablate"]
DUOS = ["Spin50", "Spin75", "VH50", "Both50"]
SHORT = [
    "sR1g10",
    "sFineV10R",
    "sFineV15",
    "sVH20R",
    "sFineB1",
    "sFineVR2",
    "sRate20R",
    "sSmY20",
    "sLap",
    "sSmI80",
    "sSpin20R",
    "s",
]
FIXED = ["swap_Spin50_VH50", "sFineVR2+sLap"]
ALT = ["vDMix", "vSMixReg"]


def read(track, code, kinds):
    out = {}
    for k in kinds:
        with np.load(state(track, code, k)) as z:
            if "index" in out:
                assert np.array_equal(out["index"], z["index"])
            for j in z.files:
                if j == "index":
                    out[j] = z[j]
                    continue
                assert j not in out, j
                out[j] = z[j].astype(float)
    return out


def collect(track, outer=0, kinds=BANK):
    # Rows of outer are never evaluated here. Every inner block excludes both groups.
    X, m, y, g, f = matrix(track)
    i = np.flatnonzero(f != outer)
    z = {}
    counts = np.zeros(len(f), int)
    for j in FOLDS:
        if j == outer:
            continue
        code = "".join(map(str, sorted((j, outer)))) if outer else str(j)
        a = read(track, code, kinds)
        idx = a.pop("index")
        tr, va = masks(f, g, code)
        assert np.array_equal(idx, np.flatnonzero(va)) and not np.any(tr & (f == outer))
        mask = f[idx] == j
        counts[idx[mask]] += 1
        for name, p in a.items():
            if name not in z:
                z[name] = np.full((len(f), p.shape[1]), np.nan)
            z[name][idx[mask]] = p[mask]
    assert (counts[i] == 1).all() and (counts[f == outer] == 0).all()
    return {k: p[i] for k, p in z.items()}, y[i], g[i], f[i]


def menu(a, alt=False):
    if alt:
        return [{k: v for k, v in a.items() if k.startswith(head)} for head in ("vD", "vS")]
    d, s = [
        {k: v for k, v in a.items() if v.shape[1] == n and not k.startswith(("v", "ab"))}
        for n in (3, 2)
    ]
    for left, right in product(DUOS, repeat=2):
        # Algebraically replace only the tilted and the central experts; cancel the old mix.
        p = a["d" + left + "Tilt"] + a["d" + right + "Mid"] - a["dyn"]
        assert p.min() > -1e-5 and np.allclose(p.sum(1), 1, atol=1e-6)
        q = np.maximum(p, 0)
        d["swap_" + left + "_" + right] = q / q.sum(1, keepdims=True)
    for n in (2, 3):
        for names in combinations(SHORT, n):
            s["+".join(names)] = sum(a[k] for k in names) / n
    return d, s


def person_score(y, h, g):
    _, code = np.unique(g, return_inverse=True)
    return fast_score(y, h, code, len(np.unique(g)))


def fast_score(y, h, code, n):
    a = np.bincount(code * 36 + y * 6 + h, minlength=n * 36).reshape(n, 6, 6)
    return (2 * np.diagonal(a, axis1=1, axis2=2) / np.maximum(1, a.sum(1) + a.sum(2))).mean()


def choose(a, y, g, outer, rows, alt):
    # Fixed, hard group assignment. Dynamic and upright-static decisions occupy disjoint
    # sets of rows and output columns. Counts and macro F1 differences are additive.
    d, s = menu(a, alt)
    root = a["rS561"]
    group = np.stack((root[:, :3].sum(1), root[:, 3:5].sum(1), root[:, 5]), axis=1).argmax(1)
    h = np.where(
        group == 0,
        d[next(iter(d))].argmax(1),
        np.where(group == 1, 3 + s[next(iter(s))].argmax(1), 5),
    )
    subjects, code = np.unique(g, return_inverse=True)
    dest = []
    for j, choices in enumerate((d, s)):
        valid = group == j
        order = []
        for r, (name, p) in enumerate(choices.items()):
            h[valid] = p[valid].argmax(1) + 3 * j
            val = fast_score(y, h, code, len(subjects))
            order.append(
                dict(
                    outer=outer,
                    family="Spectrum" if alt else "Fixed",
                    branch="S" if j else "D",
                    model=name,
                    ordinal=r,
                    persons=len(subjects),
                    n=len(y),
                    errors=int((h != y).sum()),
                    branch_errors=int((h[valid] != y[valid]).sum()),
                    person=val,
                )
            )
        win = min(order, key=lambda q: (q["errors"], -round(q["person"], 13), q["ordinal"]))
        dest.append(win["model"])
        rows.extend({**q, "selected": int(q is win)} for q in order)
        h[valid] = choices[dest[-1]][valid].argmax(1) + 3 * j
    p = combine(root, d[dest[0]], s[dest[1]])
    assert (p.argmax(1) == h).all()
    return dict(
        dynamic=dest[0],
        static=dest[1],
        n=len(y),
        errors=int((h != y).sum()),
        person=person_score(y, h, g),
        roster=list(map(int, subjects)),
    )


def lock(track):
    out = {}
    rows = []
    for outer in [0, *FOLDS]:
        z, y, g, f = collect(track, outer)
        out[str(outer)] = {
            name: choose(z, y, g, outer, rows, alt)
            for alt, name in [(False, "Nested"), (True, "VNested")]
        }
        print(track, outer, [list(x.values())[:4] for x in out[str(outer)].values()], flush=True)
    file = RES / f"{track}_inner.csv"
    pd.DataFrame(rows).to_csv(file, index=False)
    code = [
        p
        for p in (ROOT / "src").glob("*.py")
        if p.stem
        in (
            "core",
            "data",
            "prepare",
            "features",
            "reference",
            "augment",
            "mkl",
            "trees",
            "neural",
            "pfn",
            "featuresel",
            "metric",
            "regular",
            "coupling",
            "focus",
            "spectrum",
            "alternate",
            "plain",
            "ablate",
            "predict",
            "repeat",
            "choose",
        )
    ]
    files = [
        *code,
        file,
        ROOT / "PROTOCOL.md",
        ROOT / "SECOND_ROUND.md",
        ROOT / "inputs/subject_folds.csv",
    ]
    writej(
        RES / f"{track}_lock.json",
        dict(
            track=track,
            selection=out,
            primary="sCross",
            fixed=FIXED,
            alternate=ALT,
            hashes={str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
        ),
    )


def load_lock(track):
    z = json.loads((RES / f"{track}_lock.json").read_text())
    for p, h in z["hashes"].items():
        assert digest(ROOT / p) == h, p
    assert z["fixed"] == FIXED and z["alternate"] == ALT
    return z["selection"]


if __name__ == "__main__":
    for t in sys.argv[1:]:
        lock(t)
