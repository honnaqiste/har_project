"""Full double exclusion for candidate choice. Third held-out fold for trained weights."""

from functools import lru_cache
import json
from itertools import product
import numpy as np
import pandas as pd
from prepare import ROOT, RES, writej, digest
from data import matrix, state, FOLDS
from system6 import substitute
from repeat import FOUR

INITIAL = ["Rebuilt", "A", "B", "C", "AB", "AC", "BC", "ABC"]
GRID = ["".join(names) for names in product(["", "Hybrid"], ["Split", "Quiet"], ["Soft", "Hard"])]
MIX = {
    "Quartet": FOUR,
    "Octet": GRID,
    "Duo": ["SplitHard", "HybridQuietSoft"],
    "HardDuo": ["QuietHard", "SplitHard"],
    "HybridDuo": ["HybridQuietSoft", "HybridSplitHard"],
    "PoseMean": ["SoftSplitHard", "TiltQuietSoft", "WideQuietHard", "HybridQuietSoft"],
    "Triad": ["SplitHard", "HybridQuietSoft", "GyroThin"],
    "BasePair": ["QuietSoft", "SplitHard"],
}
for n in ["SplitHard", "QuietSoft", "QuietHard", "SplitSoft", "QuietSharp"]:
    MIX["Avg" + n] = [
        p + n
        for p in ["", "Soft", "Wide", "Axis", "Tilt", "Middle", "Early", "Late", "Hybrid", "Triple"]
    ]


def margin(z, models):
    return sum(z[k] for k in models) / len(models)


def bank(t, e, full=False):
    with np.load(state(t, e, "route0")) as a:
        ix, p = a["index"], a["p"]
    groups = ["first", "domain", "tune", "resample"]
    if full and e != "0":
        groups += ["screen", "delta", "scale"]
    z = {}
    family = {}
    for part in groups:
        with np.load(state(t, e, part)) as q:
            assert np.array_equal(q["index"], ix)
            for k in q.files:
                if k == "index" or (
                    part == "first" and k not in INITIAL and not (full and e != "0")
                ):
                    continue
                name = (
                    "Probe_"
                    if part == "screen"
                    else "Lag_"
                    if part == "scale"
                    else "K_"
                    if part == "delta"
                    else ""
                ) + k
                assert name not in z
                z[name] = q[k]
                family[name] = part
    for k, models in MIX.items():
        z[k] = margin(z, models)
        family[k] = "mixture"
    return ix, p, z, family


def scores(y, h, g):
    ids = np.unique(g, return_inverse=True)
    mat = np.bincount(ids[1] * 36 + y * 6 + h, minlength=len(ids[0]) * 36).reshape(-1, 6, 6)
    f = (2 * np.diagonal(mat, axis1=-2, axis2=-1) / np.maximum(1, mat.sum(-1) + mat.sum(-2))).mean()
    return int((y != h).sum()), float(f)


@lru_cache(14)
def block(t, e):
    idx, p, s, family = bank(t, e)
    return idx, {k: substitute(p, v).argmax(1) for k, v in s.items()}, family


def train_scores(t, outer, y, g, f):
    allrows = np.flatnonzero(f != outer)
    counts = np.zeros(len(y), int)
    h = {}
    for j in FOLDS:
        if outer == j:
            continue
        e = "".join(map(str, sorted((j, outer)))) if outer else str(j)
        ix, z, family = block(t, e)
        assert np.array_equal(ix, np.flatnonzero(np.isin(f, [int(k) for k in e])))
        b = f[ix] == j
        counts[ix[b]] += 1
        for k, v in z.items():
            if k not in h:
                h[k] = np.full(len(y), -1)
            h[k][ix[b]] = v[b]
    assert np.array_equal(counts, (f != outer).astype(int))
    rows = []
    for n, (k, v) in enumerate(h.items()):
        assert (v[allrows] >= 0).all() and (v[f == outer] == -1).all()
        m, p = scores(y[allrows], v[allrows], g[allrows])
        rows.append(
            dict(
                outer=outer,
                family=family[k],
                order=n,
                model=k,
                people=len(np.unique(g[allrows])),
                n=len(allrows),
                errors=m,
                person=p,
            )
        )
    return pd.DataFrame(rows)


def choose(tbl):
    order = tbl.assign(priority=tbl.person.round(13)).sort_values(
        ["errors", "priority", "order"], ascending=[True, False, True]
    )
    check = {
        "Nested": np.ones(len(order), bool),
        "OldNested": order.model.str.startswith("Old") | order.model.isin(["Rebuilt"]),
        "Compact": order.model.isin(GRID + ["Octet"]),
    }
    return {k: order.loc[mask, "model"].iloc[0] for k, mask in check.items()}


def lock(t):
    _, m, y, g, f = matrix(t)
    tables = []
    w = {}
    for outer in [0, *FOLDS]:
        tb = train_scores(t, outer, y, g, f)
        selected = choose(tb)
        w[str(outer)] = selected
        for key, k in selected.items():
            tb[key] = (tb.model == k).astype(int)
        tables.append(tb)
    a = pd.concat(tables, ignore_index=True)
    p = RES / f"{t}_inner.csv"
    a.to_csv(p, index=False)
    files = list((ROOT / "src").glob("*.py"))
    excluded = [
        "publish",
        "webtest",
        "dashboard",
        "paper",
        "plots",
        "print_report",
        "analysis",
        "diagnostics",
        "validation",
        "audit",
    ]
    files = [b for b in files if b.stem not in excluded]
    files += [
        p,
        ROOT / "PROTOCOL.md",
        ROOT / "EXPLORATION.md",
        ROOT / "inputs/plan.sha256",
        ROOT / "inputs/subject_folds.csv",
    ]
    meta = {
        "track": t,
        "selection": w,
        "Fixed": FOUR,
        "candidates": len(tables[0]),
        "digest": {str(file.relative_to(ROOT)): digest(file) for file in sorted(files)},
    }
    writej(RES / f"{t}_lock.json", meta)
    print(t, meta["candidates"], w, flush=True)


def verify(t):
    z = json.loads((RES / f"{t}_lock.json").read_text())
    for n, h in z["digest"].items():
        if digest(ROOT / n) != h:
            raise ValueError("Changed after lock " + n)
    return z["selection"]


if __name__ == "__main__":
    for t in ("raw3", "bridge"):
        block.cache_clear()
        lock(t)
    (ROOT / "validation/development.sha256").write_text(
        "".join(
            digest(RES / f"{t}_lock.json") + f"  results/{t}_lock.json\n"
            for t in ["raw3", "bridge"]
        )
    )
