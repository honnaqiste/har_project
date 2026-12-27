"""Build paired tables. No model fitting or post-evaluation choices."""

from collections import Counter
import numpy as np
import pandas as pd
from base import keys, TRACKS
from prepare import RES, ROOT, LABELS
from data import state
from primary import fields
from external import inner
from lock import NAMES, checked
from system6 import substitute
from panel import metrics
from sklearn.metrics import confusion_matrix
import sys


def arr(t, e, typ):
    with np.load(state(t, e, typ)) as z:
        return dict(z)


def frame(t, e, reselect=False):
    c = fields(t, e)
    h = arr(t, e, "locomotion")
    d = arr(t, e, "locked")
    one = arr(t, e, "one")
    for w in [h, d, one]:
        assert np.array_equal(w["index"], c.test)
    v = c.m.loc[c.test].copy()
    if e.startswith("s"):
        v["fold"] = int(e[1:])
    if e.startswith("r"):
        v["fold"] = int(e[-1])
    if e == "hard":
        v["fold"] = -1
    v["QSmooth"] = one["QSmooth"]
    if e.startswith("a"):
        b = pd.read_csv(ROOT / "inputs" / f"{t}_repeated.csv")
        b = b[b.check == "seed" + str(410 + int(e[1]))].reset_index(drop=True)
        assert np.array_equal(b.loc[c.test, ["subject", "y", "row"]], v[["subject", "y", "row"]])
        v["Quartet"] = b.loc[c.test, "Quartet"]
    else:
        r = arr(t, e, "ref")
        assert np.array_equal(r["index"], c.test)
        v["Quartet"] = r["Quartet"]
    z = h["p"]
    assert not set(d["train"]) & set(v.subject)
    assert set(d["train"]) == set(c.g[c.tr])
    for name in NAMES:
        if name in d:
            v[name if name != "Far" else "Flex"] = substitute(z, d[name]).argmax(1) + 1
    picks = []
    if reselect:
        win, picks = inner(c)
        v["Nested"] = v["Flex" if win == "Far" else win]
    if e in keys("cv"):
        primary = arr(t, e, "primary")
        assert np.array_equal(primary["index"], c.test)
        v["Compass"] = primary["p"].argmax(1) + 1
        v["OldGait"] = substitute(arr(t, e, "route7")["p"], d["Far"]).argmax(1) + 1
    v["margin"] = d["Far"]
    v["routed"] = z.argmax(1) + 1
    v["change"] = np.select(
        [
            (v.y != v.Quartet) & (v.y == v.Flex),
            (v.y == v.Quartet) & (v.y != v.Flex),
            (v.y != v.Quartet) & (v.y != v.Flex),
        ],
        ["fixed", "added", "shared"],
        default="correct",
    )
    return (
        v,
        picks,
        dict(
            track=t,
            split_id=e,
            train=" ".join(map(str, d["train"])),
            holdout=" ".join(map(str, sorted(v.subject.unique()))),
            train_n=sum(c.tr),
            test_n=len(v),
            overlap=len(set(d["train"]) & set(v.subject)),
        ),
    )


def class_metrics(cm):
    n = cm.sum(1)
    pred = cm.sum(0)
    k = np.diag(cm)
    return np.column_stack(
        (n, pred, k, k / np.maximum(pred, 1), k / np.maximum(n, 1), 2 * k / np.maximum(n + pred, 1))
    )


def statistics(m, k):
    y = m.y.values
    g = m.subject.values
    h = m[k].values
    z = metrics(y, g, h)
    cm = confusion_matrix(y, h, labels=range(1, 7))
    fs = class_metrics(cm)
    people = []
    for s, a in m.groupby("subject"):
        l = confusion_matrix(a.y, a[k], labels=range(1, 7))
        people.append(
            dict(
                subject=s,
                n=len(a),
                errors=sum(a.y != a[k]),
                acc=np.mean(a.y == a[k]),
                f1=class_metrics(l)[:, 5].mean(),
                dynamic=l[:3].sum() - np.trace(l[:3, :3]),
                sit_stand=l[3, 4],
                stand_sit=l[4, 3],
            )
        )
    p = pd.DataFrame(people)
    z.update(
        macro=fs[:, 5].mean(),
        mean_acc=p.acc.mean(),
        worst_acc=p.acc.min(),
        above=int(sum(100 * p.errors < p.n)),
        max_allowed=(len(m) - 1) // 100,
        passed=100 * z["errors"] < len(m),
        dynamic=int(sum((y < 4) & (y != h))),
        sit_stand=int(cm[3, 4]),
        stand_sit=int(cm[4, 3]),
        other=sum((y == 6) & (y != h)),
        routing=sum((y < 4) != (h < 4)),
        ss_total=sum(np.isin(y, [4, 5])),
        ss_acc=1 - z["ss"] / sum(np.isin(y, [4, 5])),
    )
    assert z["errors"] == z["ss"] + z["dynamic"] + z["other"]
    cls = [
        dict(
            label=j + 1,
            activity=LABELS[j],
            **dict(zip(["n", "predicted", "correct", "precision", "recall", "f1"], row)),
            **{"pred" + str(k + 1): int(cm[j, k]) for k in range(6)},
        )
        for j, row in enumerate(fs)
    ]
    return z, people, cls


def interval(v):
    return tuple(np.quantile(v, [0.025, 0.975]))


def signs(d):
    total = Counter({0: 1})
    for j in d:
        more = Counter()
        for k, v in total.items():
            more[k + j] += v
            more[k - j] += v
        total = more
    return sum(v for k, v in total.items() if abs(k) >= abs(sum(d))) / 2 ** len(d)


def pairs(m, baseline, k, scores):
    y = m.y.values
    a = m[baseline].values != y
    b = m[k].values != y
    p = pd.DataFrame(scores[k])
    q = pd.DataFrame(scores[baseline])
    n = p.n.values
    d = q.errors.values - p.errors.values
    idx = np.random.default_rng(71119).integers(len(n), size=(20000, len(n)))
    den = n[idx].sum(1)
    lo, hi = interval(d[idx].sum(1) / den)
    al, ah = interval(1 - p.errors.values[idx].sum(1) / den)
    fl, fh = interval((p.f1.values - q.f1.values)[idx].mean(1))
    return dict(
        baseline=baseline,
        model=k,
        n=len(y),
        fixed=sum(a & ~b),
        added=sum(~a & b),
        shared=sum(a & b),
        net=sum(d),
        wins=sum(d > 0),
        ties=sum(d == 0),
        losses=sum(d < 0),
        delta=d.sum() / n.sum(),
        lo=lo,
        hi=hi,
        acc_lo=al,
        acc_hi=ah,
        person_delta=p.f1.mean() - q.f1.mean(),
        person_lo=fl,
        person_hi=fh,
        signflip=signs(d),
        net_without_best=d.sum() - max(d),
    )


def build(main=True, stress=True):
    checked()
    splits = ["cv", "loso", "hard", "review"]
    rows = []
    classes = []
    people = []
    tests = []
    decisions = []
    partitions = []
    diffs = []
    for t in TRACKS:
        if main:
            for s in splits:
                frames = []
                for e in keys(s):
                    a, r, p = frame(t, e, s != "hard")
                    frames.append(a)
                    partitions.append(p)
                    decisions += r
                m = pd.concat(frames).sort_index().reset_index(drop=True)
                assert not m.duplicated(["subject", "row"]).any()
                if s == "cv":
                    tab = pd.read_csv(RES / f"{t}_panel.csv")
                    assert np.array_equal(tab["Flex_Far"], m.Flex)
                m.to_csv(RES / f"{t}_{s}_windows.csv", index=False)
                diffs.append(
                    m.loc[
                        m.change != "correct",
                        ["subject", "row", "y", "Quartet", "Flex", "change", "margin"],
                    ].assign(track=t, split=s)
                )
                scores = {}
                for k in [
                    "QSmooth",
                    "Quartet",
                    "Compass",
                    "OldGait",
                    "Neutral",
                    "Mid",
                    "Near",
                    "Q",
                    "S",
                    "Nested",
                    "Flex",
                ]:
                    if k not in m:
                        continue
                    z, personal, cats = statistics(m, k)
                    meta = dict(track=t, split=s, model=k)
                    rows.append(meta | z)
                    scores[k] = personal
                    people.extend([meta | v for v in personal])
                    classes.extend([meta | v for v in cats])
                for a, k in [
                    ("QSmooth", "Flex"),
                    ("Quartet", "Flex"),
                    ("Quartet", "Compass"),
                    ("Quartet", "Nested"),
                    ("Mid", "Flex"),
                    ("Neutral", "Mid"),
                ]:
                    if k in scores:
                        tests.append(dict(track=t, split=s) | pairs(m, a, k, scores))
                print(
                    t,
                    s,
                    "errors",
                    [
                        (a["model"], a["errors"])
                        for a in rows
                        if a["split"] == s and a["track"] == t
                    ],
                    flush=True,
                )
        if stress:
            groups = []
            for code in (
                ["seed410"]
                + [f"seed{i}" for i in range(411, 415)]
                + [f"group{i}" for i in range(1, 6)]
            ):
                if code == "seed410":
                    m = pd.read_csv(RES / f"{t}_cv_windows.csv")
                else:
                    items = []
                    for e in keys("seeds" if code.startswith("seed") else "groups"):
                        if e[1] != code[-1]:
                            continue
                        a, r, p = frame(t, e)
                        partitions.append(p)
                        items.append(a)
                    m = pd.concat(items).sort_index().reset_index(drop=True)
                groups.append(
                    m[["subject", "row", "y", "fold", "QSmooth", "Quartet", "Flex"]].assign(
                        check=code
                    )
                )
            w = pd.concat(groups, ignore_index=True)
            w.to_csv(RES / f"{t}_repeat.csv", index=False)
    if main:
        for name, a in [
            ("summary", rows),
            ("people", people),
            ("classes", classes),
            ("pairs", tests),
            ("choices", decisions),
        ]:
            pd.DataFrame(a).to_csv(RES / f"{name}.csv", index=False)
        pd.concat(diffs, ignore_index=True).to_csv(RES / "errors.csv", index=False)
    if stress:
        tab = []
        per = []
        freq = []
        for t in TRACKS:
            m = pd.read_csv(RES / f"{t}_repeat.csv")
            for k, v in m.groupby("check"):
                for name in ["QSmooth", "Quartet", "Flex"]:
                    z, p, _ = statistics(v, name)
                    meta = dict(track=t, check=k, model=name)
                    tab.append(meta | z)
                    per.extend(meta | d for d in p)
            for tag in ["seed", "group"]:
                u = m[m.check.str.startswith(tag)].copy()
                for k in ["Quartet", "Flex"]:
                    u[k] = (u[k] != u.y).astype(int)
                a = (
                    u.groupby(["subject", "row", "y"])[["Quartet", "Flex"]]
                    .sum()
                    .reset_index()
                    .assign(track=t, repeat=tag)
                )
                freq.append(a)
        pd.DataFrame(tab).to_csv(RES / "stress.csv", index=False)
        pd.DataFrame(per).to_csv(RES / "stress_people.csv", index=False)
        pd.concat(freq).to_csv(RES / "frequency.csv", index=False)
    if main and stress:
        pd.DataFrame(partitions).to_csv(RES / "partitions.csv", index=False)


if __name__ == "__main__":
    build(stress="main" not in sys.argv)
