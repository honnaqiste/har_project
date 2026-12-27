"""Independently recalculate reported scores from CSV. Python 3 standard library only."""

from pathlib import Path
import csv
import collections
import math
import statistics
import hashlib
import json

R = Path(__file__).resolve().parent


def read(name):
    with (R / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f1(a):
    return sum(2 * a[i][i] / max(1, sum(a[i]) + sum(r[i] for r in a)) for i in range(6)) / 6


def check(t, s):
    key = f"{t}_{s}"
    z = read(f"results/{key}_windows.csv")
    allp = read(f"results/{key}_all.csv")
    b = read(f"inputs/{key}_p4.csv")
    assert len(z) == len(allp) == len(b)
    assert all(all(v[k] == w[k] for k in v) for v, w in zip(b, z))
    folds = collections.defaultdict(set)
    for v in z:
        folds[v["subject"]].add(v["fold"])
    assert all(len(g) == 1 for g in folds.values()) and len(folds) == (21 if s == "cv" else 9)
    y = [int(v["y"]) - 1 for v in z]
    n = len(y)
    idx = [v["subject"] for v in z]
    total = {
        v["model"]: v for v in read("results/summary.csv") if v["track"] == t and v["split"] == s
    }
    assert set(total) == set(allp[0])
    for k in total:
        h = [int(v[k]) - 1 for v in allp]
        if k in z[0]:
            assert all(str(p + 1) == r[k] for p, r in zip(h, z))
        cm = {i: [[0] * 6 for _ in range(6)] for i in folds}
        mat = [[0] * 6 for _ in range(6)]
        count = 0
        for u, a, b0 in zip(idx, y, h):
            assert 0 <= b0 < 6
            cm[u][a][b0] += 1
            mat[a][b0] += 1
            count += a != b0
        f = statistics.mean(f1(a) for a in cm.values())
        d = total[k]
        assert int(d["errors"]) == count and int(d["n"]) == n
        for a, value in [
            ("acc", 1 - count / n),
            ("pooled", f1(mat)),
            ("person", f),
            ("worst", min(f1(x) for x in cm.values())),
        ]:
            assert math.isclose(float(d[a]), value, abs_tol=1e-12), (key, k, a, d[a], value)
        if k in ("FlatAlign", "Final", "Fixed", "Nested", "Spectrum", "VNested", "VFlat"):
            print(f"{key:14} {k:10} {count:>3} / {n}  {1 - count / n:.4%}   person F1 {f:.4%}")
    for x in read("results/pairs.csv"):
        if x["track"] != t or x["split"] != s:
            continue
        m, q = x["model"], x["baseline"]
        pos = sum(v[m] == v["y"] != v[q] for v in z)
        hurt = sum(v[q] == v["y"] != v[m] for v in z)
        assert int(x["correct"]) == pos and int(x["hurt"]) == hurt
        assert math.isclose((pos - hurt) / n, float(x["delta"]), abs_tol=1e-12)
    print("verified", len(total), "prediction columns")
    return set(folds)


if __name__ == "__main__":
    for t in ("raw3", "bridge"):
        people = check(t, "cv")
        held = check(t, "review")
        assert len(people | held) == 30 and not people & held
        lock = json.loads((R / f"results/{t}_lock.json").read_text())
        for f, h in lock["hashes"].items():
            assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f
    print("All columns and paired changes agree. Both model selection locks pass.")
