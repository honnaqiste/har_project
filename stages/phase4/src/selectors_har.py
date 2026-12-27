"""Fold-safe assembly. Inner scoring is branch-conditional, external scoring end-to-end."""

import json
import numpy as np
import pandas as pd
from data import FOLDS, NODES, ROOT, state, matrix
from metric import SEEDS, LOSSES
from prepare import writej, digest, RES

MIXES = {
    "Trees": ["Tree", "Extra", "LGB"],
    "Domain": ["Stable", "Smooth", "Person"],
    "Neural": ["CE", "Sup", "Cross"],
    "Blend": ["LGB", "Rank", "Stable", "Cross"],
    "Experts": ["Extra", "Stable", "Cross", "Person"],
    "Pair": ["LGB", "Stable"],
}
BASIC = ["LGB", "Tree", "Extra", "Z", "Rank", "Person", "LR", "Stable", "Smooth", *LOSSES, *MIXES]


def read(track, e, kinds):
    out = {}
    for kind in kinds:
        with np.load(state(track, e, kind)) as a:
            if "index" in out:
                assert np.array_equal(out["index"], a["index"])
            out.update(dict(a))
    return out


def parts(z, node):
    s = NODES[node]
    q = z["LGB"][:, s].astype(float)
    p = {"LGB": q / np.maximum(q.sum(1, keepdims=True), 1e-50)}
    for k in z:
        if k.startswith(node):
            p[k[1:]] = z[k].astype(float)
    for k in LOSSES:
        if k + str(SEEDS[0]) in p:
            p[k] = np.mean([p[k + str(seed)] for seed in SEEDS], axis=0)
    for k, keys in MIXES.items():
        if all(j in p for j in keys):
            p[k] = np.mean([p[j] for j in keys], axis=0)
    return p


def combine(root, dp, sp):
    p = root.astype(float).copy()
    for s, b in zip(NODES.values(), [dp, sp]):
        if b is not None:
            p[:, s] = p[:, s].sum(1, keepdims=True) * b
    assert np.allclose(p.sum(1), 1)
    return p


def score(y, h, n=6):
    cm = np.bincount(n * y + h, minlength=n * n).reshape(n, n)
    return np.mean(2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1))


def choose(track, e, keys=BASIC, kinds=("base", "metric")):
    _, _, y, g, f = matrix(track)
    scores = []
    for fold in FOLDS:
        if fold == e:
            continue
        code = "".join(map(str, sorted([fold, e]))) if e else str(fold)
        z = read(track, code, kinds)
        idx = z["index"]
        assert set(f[idx]) == set(map(int, code))
        for node, s in NODES.items():
            p = parts(z, node)
            for u in np.unique(g[f == fold]):
                use = (g[idx] == u) & (y[idx] >= s.start) & (y[idx] < s.stop)
                actual = y[idx[use]] - s.start
                assert len(np.unique(actual)) == s.stop - s.start
                for k in keys:
                    scores.append(
                        [e, fold, u, node, k, score(actual, p[k][use].argmax(1), s.stop - s.start)]
                    )
    d = pd.DataFrame(scores, columns=["outer", "inner", "subject", "node", "model", "f1"])
    assert set(d.subject) == set(g[f != e])
    win = {}
    for node in NODES:
        vals = d[d.node == node].groupby("model").f1.mean()
        win[node] = max(keys, key=lambda k: round(vals[k], 12))
    return win, d


def freeze(
    track,
    name="primary",
    keys=BASIC,
    kinds=("base", "metric"),
    sources=("models", "metric", "data", "selectors_har"),
):
    details = []
    config = {}
    for fold in [*FOLDS, 0]:
        win, d = choose(track, fold, keys, kinds)
        details.append(d)
        config[str(fold)] = win
    pd.concat(details).to_csv(RES / f"{track}_{name}_inner.csv", index=False, float_format="%.12g")
    record = dict(
        winners=config,
        candidates=keys,
        hashes={k: digest(ROOT / "src" / f"{k}.py") for k in sources},
        protocol=digest(ROOT / "PROTOCOL.md"),
    )
    writej(RES / f"{track}_{name}_lock.json", record)
    print(track, name, config, flush=True)


def assemble(track, review=False, kinds=("base", "metric")):
    config = json.loads((RES / f"{track}_primary_lock.json").read_text())["winners"]
    X, meta, y, g, f = matrix(track, review)
    output = {}
    for e in [0] if review else FOLDS:
        z = read(track, str(e), kinds)
        i = z["index"]
        assert np.array_equal(i, np.flatnonzero(f == e))
        d, s = [parts(z, k) for k in NODES]
        root = z["LGB"]
        pred = {k: v for k, v in z.items() if k.startswith("Flat") or k == "LGB"}
        for k in d:
            if k != "LGB":
                pred[k] = combine(root, d[k], s[k])
        for k in ("Tree", "Rank", "Stable", "Cross", "Blend"):
            pred["D_" + k] = combine(root, d[k], None)
            pred["S_" + k] = combine(root, None, s[k])
        choice = config[str(e)]
        pred["Primary"] = combine(root, d[choice["d"]], s[choice["s"]])
        for k, v in pred.items():
            if k not in output:
                output[k] = np.full((len(y), 6), np.nan)
            output[k][i] = v
    take = f == 0 if review else f > 0
    output = {k: v[take] for k, v in output.items()}
    assert all(np.isfinite(v).all() for v in output.values())
    return meta[take].reset_index(drop=True), output


if __name__ == "__main__":
    import sys

    freeze(sys.argv[1])
