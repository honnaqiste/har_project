"""Independent standard-library verification of every prediction column. No models imported."""

from pathlib import Path
from collections import defaultdict
import csv
import json
import math
import hashlib

ROOT = Path(__file__).resolve().parent


def rows(f):
    with (ROOT / "results" / f).open(encoding="utf-8-sig") as s:
        return list(csv.DictReader(s))


def f1(a):
    return (
        sum(2 * a[7 * i] / max(1, sum(a[i * 6 : i * 6 + 6]) + sum(a[i::6])) for i in range(6)) / 6
    )


def check(t, s):
    name = f"{t}_{s}"
    a = rows(name + "_windows.csv")
    h = rows(name + "_all.csv")
    table = {x["model"]: x for x in rows("summary.csv") if x["track"] == t and x["split"] == s}
    assert len(a) == len(h) and len(table) == len(h[0])
    n = len(a)
    people = defaultdict(set)
    for row in a:
        people[row["subject"]].add(row["fold"])
    assert all(len(k) == 1 for k in people.values())
    assert len(people) == (21 if s == "cv" else 9)
    assert len(set(int(x["row"]) for x in a)) == n
    cols = {k: [int(q[k]) - 1 for q in h] for k in h[0]}
    y = [int(q["y"]) - 1 for q in a]
    g = [q["subject"] for q in a]
    for k, values in cols.items():
        d = table[k]
        if k in a[0]:
            assert values == [int(q[k]) - 1 for q in a]
        total = [0] * 36
        by = defaultdict(lambda: [0] * 36)
        for label, pred, sid in zip(y, values, g):
            assert 0 <= pred < 6 and 0 <= label < 6
            j = 6 * label + pred
            total[j] += 1
            by[sid][j] += 1
        errors = n - sum(total[::7])
        scores = [f1(v) for v in by.values()]
        f = sum(scores) / len(scores)
        assert int(d["n"]) == n and int(d["errors"]) == errors and int(d["limit"]) == (n - 1) // 100
        assert total[22] + total[27] == int(d["sitstand"])
        for label, score in [
            ("acc", 1 - errors / n),
            ("person", f),
            ("worst", min(scores)),
            ("pooled", f1(total)),
        ]:
            assert math.isclose(float(d[label]), score, rel_tol=0, abs_tol=1e-12), (name, k, label)
        if k in ["VFlat", "VNested", "Spectrum", "ABC", "Quartet", "Compact", "Nested"]:
            print(
                f"{name:14}  {k:12} {errors:3}/{n}  {(1 - errors / n) * 100:9.5f}%   >99% {errors * 100 < n}"
            )
    count = 0
    for d in rows("pairs.csv"):
        if d["track"] != t or d["split"] != s:
            continue
        q, p = cols[d["model"]], cols[d["baseline"]]
        fix = sum(i == j != b for i, j, b in zip(q, y, p))
        hurt = sum(i != j == b for i, j, b in zip(q, y, p))
        assert int(d["correct"]) == fix and int(d["hurt"]) == hurt and int(d["net"]) == fix - hurt
        assert abs(float(d["delta"]) - (fix - hurt) / n) < 1e-12
        count += 1
    print("checked", len(cols), "outputs and", count, "pairs")
    return set(people)


def confirm(t):
    d = json.loads((ROOT / "results" / f"{t}_lock.json").read_text())
    for name, sha in d["digest"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == sha, name
    tab = rows(t + "_inner.csv")
    for j, sel in d["selection"].items():
        group = [x for x in tab if x["outer"] == j]
        assert len(group) == d["candidates"]
        for k, name in sel.items():
            assert [x["model"] for x in group if x[k] == "1"] == [name]
        best = min(
            group, key=lambda x: (int(x["errors"]), -round(float(x["person"]), 13), int(x["order"]))
        )
        assert best["model"] == sel["Nested"]
    for item in rows("partitions.csv"):
        if item["track"] == t:
            assert not set(item["train"].split()) & set(item["val"].split())
    hold = check(t, "review")
    dev = check(t, "cv")
    assert not hold & dev and len(hold | dev) == 30
    for r in rows(t + "_knockouts.csv"):
        assert r["FullCheck"] == r["Quartet"]


def independent(t):
    ref = rows(t + "_cv_windows.csv")
    order = [(r["row"], r["subject"], r["y"]) for r in ref]
    assert len(set(order)) == len(order)

    def verify_counts(part, rec):
        assert order == [(r["row"], r["subject"], r["y"]) for r in part]
        k = rec["model"]
        n = len(part)
        mistakes = sum(r[k] != r["y"] for r in part)
        assert int(rec["errors"]) == mistakes and int(rec["n"]) == n
        assert math.isclose(float(rec["acc"]), 1 - mistakes / n, abs_tol=1e-12)
        assert int(rec["sitstand"]) == sum({r[k], r["y"]} == {"4", "5"} for r in part)

    repeats = defaultdict(list)
    for r in rows(t + "_repeated.csv"):
        repeats[r["check"]].append(r)
    assert len(repeats) == 6
    for r in rows("stress.csv"):
        if r["track"] == t:
            verify_counts(repeats[r["check"]], r)
    for source in ["seed410"]:
        assert all(
            q[k] == r[k] for q, r in zip(repeats[source], ref) for k in ["Quartet", "Spectrum"]
        )
    for part in ["train", "test"]:
        table = rows(t + "_" + part + "_slots.csv")
        assert len(table) == 561
        for tag in ["M561", "Q561"]:
            assert sum(r["S561"] != r[tag] for r in table) == 55
            assert len(set(r[tag] for r in table)) == 561
    for r in rows(t + "_cv_windows.csv") + rows(t + "_review_windows.csv"):
        if t == "raw3":
            assert int(r["stop0"]) - int(r["start0"]) == 150
        if r["Spectrum"] != r["Quartet"]:
            assert {r["Spectrum"], r["Quartet"]} == {"4", "5"}
        if r["Spectrum"] not in ["4", "5"]:
            assert r["Quartet"] == r["Spectrum"]
    lock = json.loads((ROOT / "results" / (t + "_lock.json")).read_text())
    probes = [q for q in rows("label_probe.csv") if q["track"] == t]
    assert len(probes) == 5 and sum(int(r["labels"]) for r in probes) == len(ref)
    for q in probes:
        for k, value in lock["selection"][q["fold"]].items():
            assert q[k] == value
    if t == "raw3":
        output = defaultdict(list)
        for q in rows("noise_windows.csv"):
            output[q["seed"], q["mrad"]].append(q)
        assert len(output) == 10
        for r in rows("noise.csv"):
            z = output[r["seed"], r["mrad"]]
            verify_counts(z, r)
            name = r["model"]
            assert sum(a[name] != b[name] for a, b in zip(z, ref)) == int(r["flips"])
        assert all(
            r[k] == b[k] for r, b in zip(output["0", "0"], ref) for k in ["Quartet", "Spectrum"]
        )
    print(t, "repeated checks, input schemas, branch isolation and label probe verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    for t in ["raw3", "bridge"]:
        confirm(t)
        independent(t)
    print("Verified predictions, paired deltas, selection locks, groups and refits.")
