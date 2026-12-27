"""Independent checks of tables and locks. Python 3.10+ standard library only."""

from pathlib import Path
from collections import Counter, defaultdict
from math import isclose
from statistics import mean
import csv
import json
import hashlib

ROOT = Path(__file__).resolve().parent


def table(k, folder="results"):
    with (ROOT / folder / (k + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def groups(rows, attribute):
    a = defaultdict(list)
    for r in rows:
        a[r[attribute]].append(r)
    return a


def near(x, y):
    if not isclose(float(x), float(y), rel_tol=0, abs_tol=1e-10):
        raise ValueError((x, y))


def measure(rows, k):
    cm = Counter((int(r["y"]), int(r[k])) for r in rows)
    assert all(1 <= y <= 6 and 1 <= h <= 6 for y, h in cm)
    n = sum(cm.values())
    err = sum(c for (a, b), c in cm.items() if a != b)
    f1 = []
    for i in range(1, 7):
        den = sum(cm[i, h] + cm[h, i] for h in range(1, 7))
        f1.append(2 * cm[i, i] / max(1, den))
    return err, mean(f1), cm


def validate(rows, item, classes=None, people=None):
    k = item["model"]
    n = len(rows)
    e, f, cm = measure(rows, k)
    assert n == int(item["n"]) and e == int(item["errors"])
    near(1 - e / n, item["acc"])
    near(f, item["macro"])
    assert (100 * e < n) == (item["passed"] == "True") and int(item["max_allowed"]) == (
        n - 1
    ) // 100
    for key, ids in [("dynamic", (1, 2, 3)), ("ss", (4, 5)), ("other", (6,))]:
        assert int(item[key]) == sum(c for (a, b), c in cm.items() if a != b and a in ids)
    assert (cm[4, 5], cm[5, 4]) == (int(item["sit_stand"]), int(item["stand_sit"]))
    if classes:
        for i in range(1, 7):
            z = classes[item["track"], item["split"], k, str(i)]
            for j in range(1, 7):
                assert cm[i, j] == int(z["pred" + str(j)])
    scores = []
    count = 0
    for s, vals in groups(rows, "subject").items():
        h, m, _ = measure(vals, k)
        scores.append(m)
        count += h * 100 < len(vals)
        if people:
            z = people[item["track"], item["split"], k, s]
            assert int(z["errors"]) == h
            near(z["f1"], m)
            near(z["acc"], 1 - h / len(vals))
    near(mean(scores), item["person"])
    near(min(scores), item["worst"])
    near(mean(sorted(scores)[:5]), item["tail"])
    assert int(item["above"]) == count


def sha(file):
    for x in (ROOT / file).read_text().splitlines():
        h, name = x.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == h, name


def check():
    if not __debug__:
        raise RuntimeError("Run without -O")
    for f in ["first", "dynamic", "locked"]:
        sha("validation/" + f + ".sha256")
    if (ROOT / "SHA256SUMS").exists():
        sha("SHA256SUMS")
    cases = table("summary")
    stat = table("stress")
    pairs = table("pairs")
    classes = {(z["track"], z["split"], z["model"], z["label"]): z for z in table("classes")}
    people = {(z["track"], z["split"], z["model"], z["subject"]): z for z in table("people")}
    lock = json.loads((ROOT / "results/lock.json").read_text())
    assert lock["fixed"] == "Flex_Far"
    for v in table("partitions"):
        assert not set(v["train"].split()) & set(v["holdout"].split()) and v["overlap"] == "0"
    for t, n, n2 in [("raw3", 6191, 2502), ("bridge", 6752, 2690)]:
        old = groups(table(t + "_repeated", "inputs"), "check")
        train = table(t + "_cv_windows")
        lookup = [(r["row"], r["subject"], r["y"]) for r in train]
        assert len(set(lookup)) == len(lookup) == n
        for part in ["train", "test"]:
            a = table(t + "_" + part + "_columns")
            assert [int(r["column"]) for r in a] == list(range(1, 562))
            assert sum(r["Q561"] != r["Flex561"] for r in a) == 11
            assert max(float(r["max_abs_error"]) for r in a) < 1e-9
        for s in ["cv", "loso", "hard", "review"]:
            d = table(f"{t}_{s}_windows")
            ids = set(r["subject"] for r in d)
            if s in ("cv", "loso"):
                assert len(ids) == 21 and [(r["row"], r["subject"], r["y"]) for r in d] == lookup
            if s == "hard":
                assert ids == {"5", "6", "7"}
            if s == "review":
                assert len(d) == n2 and len(ids) == 9 and not ids & set(r["subject"] for r in train)
                rep = table(t + "_replay")
                assert len(rep) == n2
                for r, q in zip(d, rep):
                    p = [float(q[f"score{i}"]) for i in range(1, 7)]
                    near(sum(p), 1)
                    assert p.index(max(p)) + 1 == int(r["Flex"])
            for r in d:
                if t == "raw3":
                    assert (
                        int(r["stop0"]) - int(r["start0"]) == 150
                        and int(r["segment_start"]) <= int(r["start0"])
                        and int(r["stop0"]) <= int(r["segment_end"])
                    )
                else:
                    assert int(r["next_row"]) == int(r["row"]) + 1
                if int(r["routed"]) in (4, 5):
                    assert int(r["Flex"]) == (4 if float(r["margin"]) >= 0 else 5)
                else:
                    assert r["Flex"] == r["routed"]
            if s in ["cv", "review"]:
                previous = table(f"{t}_{s}_windows", "inputs")
                assert len(previous) == len(d)
                assert all(
                    all(r[k] == q[k] for k in ["row", "y", "subject", "QSmooth", "Quartet"])
                    for r, q in zip(d, previous)
                )
            if s == "loso":
                assert all(r["Quartet"] == q["Quartet"] for r, q in zip(d, old["LOSO"]))
            for u in cases:
                if (u["track"], u["split"]) == (t, s):
                    validate(d, u, classes, people)
            for u in pairs:
                if (u["track"], u["split"]) != (t, s):
                    continue
                matches = Counter((r["y"] != r[u["baseline"]], r["y"] != r[u["model"]]) for r in d)
                assert (matches[True, False], matches[False, True], matches[True, True]) == tuple(
                    int(u[k]) for k in ["fixed", "added", "shared"]
                )
                near((int(u["fixed"]) - int(u["added"])) / len(d), u["delta"])
            print(
                t,
                s,
                "  ".join(
                    f"{k} {measure(d, k)[0]}/{len(d)}" for k in ["QSmooth", "Quartet", "Flex"]
                ),
            )
        a = groups(table(t + "_repeat"), "check")
        assert len(a) == 10
        for k, rows in a.items():
            assert [(r["row"], r["subject"], r["y"]) for r in rows] == lookup
            if k.startswith("seed"):
                assert all(u["Quartet"] == v["Quartet"] for u, v in zip(rows, old[k]))
            assert len(groups(rows, "fold")) == 5
            assert all(
                len(set(v["fold"] for v in u)) == 1 for u in groups(rows, "subject").values()
            )
            for u in stat:
                if u["track"] == t and u["check"] == k:
                    validate(rows, u)
        for k in ["seed", "group"]:
            print(
                t,
                k,
                sum(measure(rows, "Flex")[0] * 100 < n for j, rows in a.items() if j.startswith(k)),
                "of 5 above 99%",
            )
        choices = groups([r for r in table("choices") if r["track"] == t], "outer")
        assert len(choices) == 27
        for v in choices.values():
            assert len(v) == 6 and [r for r in v if r["chosen"] == "True"] == [
                min(v, key=lambda r: (int(r["errors"]), float(r["person_error"])))
            ]
    for q in table("replay"):
        assert int(q["ncol"]) == 561 and float(q["recovery"]) < 1e-10
    assert len(table("partitions")) == 146 and len(stat) == 60
    for t in ("raw3", "bridge"):
        v = groups([x for x in table("addback") if x["track"] == t], "target")
        for s, r in v.items():
            assert all(s not in z["trained"].split() for z in r)
            a = [x for x in table("contributions") if x["track"] == t and x["target"] == s]
            near(sum(float(x["recovered"]) for x in a), int(r[0]["errors"]) - int(r[-1]["errors"]))
    add = defaultdict(list)
    for w in table("addback_windows"):
        add[w["track"], w["target"], w["added"]].append(w)
    removed = defaultdict(list)
    for w in table("delete_one_windows"):
        removed[w["track"], w["subject"], w["excluded"]].append(w)
    assert len(add) == 40 and len(removed) == 80
    for q in table("addback"):
        rows = add[q["track"], q["target"], q["added"]]
        assert len(rows) == int(q["n"]) and len(set(q["trained"].split())) == int(q["ntrain"])
        assert measure(rows, "Flex")[0] == int(q["errors"])
    for q in table("delete_one"):
        rows = removed[q["track"], q["target"], q["excluded"]]
        assert q["target"] != q["excluded"]
        before = measure(rows, "Flex")[0]
        after = measure(rows, "without")[0]
        assert [before, after, after - before] == [int(q[k]) for k in ("base", "errors", "extra")]
    for t in ("raw3", "bridge"):
        a = table(t + "_perturbed")
        for row in table("challenge"):
            if row["track"] == t:
                assert measure(a, row["condition"])[0] == int(row["errors"])
                assert sum(r[row["condition"]] != r["Original"] for r in a) == int(row["flips"])
    print("OK 40 addback fits, 80 deletions, 18 conditions")
    print(
        "OK",
        len(cases),
        "main model metrics",
        len(stat),
        "repeated metrics",
        len(pairs),
        "pairs",
        len(people),
        "person rows",
    )


if __name__ == "__main__":
    check()
