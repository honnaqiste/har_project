"""Derive all statistics from paired, full-coverage predictions. No model tuning here."""

import sys
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from advance import output
from prepare import RES, ROOT, LABELS
from data import matrix, state, masks, FOLDS
from selectors_har import score

HEAD = [
    "LGB",
    "FlatRBF",
    "FlatClean",
    "FlatGravity",
    "FlatAug",
    "FlatAlign",
    "Primary",
    "Nested2",
    "Final",
    "OnlyD",
    "OnlyS",
    "Tree",
    "Person",
    "Rank",
    "Stable",
    "Cross",
    "CE",
    "Sup",
    "Clean",
    "Gravity",
    "Align",
    "Aug",
    "Pitch",
    "AugStable",
    "NoAug",
    "NoGate",
    "Fixed",
    "SimpleMix",
]


def save(df, name):
    df.to_csv(RES / f"{name}.csv", index=False, float_format="%.12g")


def cmat(y, h):
    return np.bincount(y * 6 + h, minlength=36).reshape(6, 6)


def detailed(y, h):
    c = cmat(y, h)
    hits = np.diag(c)
    recall = hits / np.maximum(1, c.sum(1))
    prec = hits / np.maximum(1, c.sum(0))
    return c, prec, recall, 2 * hits / np.maximum(1, c.sum(1) + c.sum(0))


def pair_stats(y, b, h, groups, bs):
    gc = np.array([[score(y[m], k[m]) for m in groups] for k in (b, h)])
    d = gc[1] - gc[0]
    dc = np.array([int((b[m] != y[m]).sum()) - int((h[m] != y[m]).sum()) for m in groups])
    denom = np.array([m.sum() for m in groups])
    count = np.array([(b[m] != y[m]).sum() for m in groups])
    fci = np.percentile(d[bs].mean(1), [2.5, 97.5])
    aci = np.percentile(dc[bs].sum(1) / denom[bs].sum(1), [2.5, 97.5])
    rem = (d.sum() - d) / (len(d) - 1)
    gain = (b != y) & (h == y)
    loss = (b == y) & (h != y)
    up = int((d > 1e-12).sum())
    down = int((d < -1e-12).sum())
    return dict(
        delta=d.mean(),
        lo=fci[0],
        hi=fci[1],
        delta_acc=dc.sum() / len(y),
        acc_lo=aci[0],
        acc_hi=aci[1],
        correct=int(gain.sum()),
        hurt=int(loss.sum()),
        both_error=int(((b != y) & (h != y)).sum()),
        relative=dc.sum() / count.sum() if count.sum() > 0 else 0,
        up=up,
        tied=len(groups) - up - down,
        down=down,
        loo_min=rem.min(),
        loo_max=rem.max(),
        sign_p=binomtest(up, up + down).pvalue if up + down else 1.0,
    )


def score_set(track, split, m, pred, collect, compare_to):
    y = m.y.values.astype(int) - 1
    g = m.subject.values
    subjects = np.unique(g)
    groups = [g == u for u in subjects]
    bs = np.random.default_rng(2341).integers(len(groups), size=(20000, len(groups)))
    assert set(y) == set(range(6))
    for name, h in pred.items():
        assert len(y) == len(h) and set(h) <= set(range(6))
        meta = dict(track=track, split=split, model=name)
        c, precision, recall, f1 = detailed(y, h)
        people = []
        for u, b in zip(subjects, groups):
            cf = score(y[b], h[b])
            people.append(cf)
            collect["people"].append(
                dict(
                    **meta,
                    subject=u,
                    n=b.sum(),
                    f1=cf,
                    acc=(y[b] == h[b]).mean(),
                    errors=(y[b] != h[b]).sum(),
                    dynamic=((h != y) & (y < 3) & b).sum(),
                    sitstand=(((y == 3) & (h == 4) | (y == 4) & (h == 3)) & b).sum(),
                )
            )
        collect["summary"].append(
            dict(
                **meta,
                n=len(y),
                people=len(groups),
                correct=(y == h).sum(),
                errors=(y != h).sum(),
                acc=(y == h).mean(),
                pooled=f1.mean(),
                balanced=recall.mean(),
                person=np.mean(people),
                worst=np.min(people),
                worst_id=subjects[np.argmin(people)],
                sd=np.std(people, ddof=1),
                dynamic=((h != y) & (y < 3)).sum(),
                sitstand=c[3, 4] + c[4, 3],
                other=(y != h).sum() - ((h != y) & (y < 3)).sum() - c[3, 4] - c[4, 3],
            )
        )
        for j in range(6):
            collect["classes"].append(
                dict(
                    **meta,
                    activity=LABELS[j],
                    y=j + 1,
                    n=c[j].sum(),
                    precision=precision[j],
                    recall=recall[j],
                    f1=f1[j],
                    **{f"h{i + 1}": c[j, i] for i in range(6)},
                )
            )
        if name in HEAD:
            for base in compare_to:
                if base != name and base in pred:
                    collect["pairs"].append(
                        dict(**meta, baseline=base, **pair_stats(y, pred[base], h, groups, bs))
                    )
        if name in ("Final", "LGB", "FlatAlign", "FlatAug", "Primary", "Nested2"):
            for e in sorted(m.fold.unique()) if "fold" in m else []:
                b = m.fold.values == e
                collect["folds"].append(
                    dict(
                        **meta,
                        fold=e,
                        n=b.sum(),
                        errors=(h[b] != y[b]).sum(),
                        acc=(y[b] == h[b]).mean(),
                        person=np.mean([score(y[t], h[t]) for t in groups if (t & b).any()]),
                    )
                )
    for a, b in [
        ("Sup", "CE"),
        ("Cross", "Sup"),
        ("Cross", "CE"),
        ("Stable", "Person"),
        ("Person", "Rank"),
        ("Gravity", "Clean"),
        ("Align", "Gravity"),
        ("Aug", "Clean"),
        ("Final", "NoGate"),
        ("Final", "Fixed"),
        ("Final", "Nested2"),
    ]:
        if a in pred and b in pred:
            collect["pairs"].append(
                dict(
                    track=track,
                    split=split,
                    model=a,
                    baseline=b,
                    **pair_stats(y, pred[b], pred[a], groups, bs),
                )
            )


def main(include_review=True, loso=True):
    collect = {
        k: [] for k in ["summary", "people", "classes", "pairs", "folds", "partitions", "curves"]
    }
    for track in ("raw3", "bridge"):
        refs = ["LGB", "FlatAlign" if track == "raw3" else "FlatAug"]
        for review in [False, True] if include_review else [False]:
            split = "review" if review else "cv"
            m, p = output(track, review)
            for k, v in p.items():
                assert (
                    v.shape == (len(m), 6)
                    and np.isfinite(v).all()
                    and v.min() >= 0
                    and np.allclose(v.sum(1), 1)
                )
            pred = {k: v.argmax(1) for k, v in p.items()}
            if track == "raw3":
                hist = pd.read_csv(ROOT / "inputs/phase3_LGB.csv").query("split==@split")
                for col in m:
                    assert np.array_equal(hist[col].values, m[col].values)
                assert np.array_equal(hist.h_LGB.values, pred["LGB"] + 1)
            m = m.assign(split=split)
            frame = pd.concat([m, pd.DataFrame({k: v + 1 for k, v in pred.items()})], axis=1)
            save(frame, f"{track}_{split}_windows")
            np.savez_compressed(
                RES / f"{track}_{split}_scores.npz",
                **{k: v.astype("float64") for k, v in p.items() if k in HEAD},
            )
            save(
                frame[
                    (frame.LGB != frame.y) | (frame.Final != frame.y) | (frame[refs[1]] != frame.y)
                ][list(m) + ["LGB", refs[1], "Primary", "Nested2", "Final"]],
                f"{track}_{split}_errors",
            )
            score_set(track, split, m, pred, collect, refs)
            if track == "raw3":
                for off in [0, 1]:
                    b = (m.offset_index.values % 2) == off
                    mm = m[b]
                    assert (mm.groupby("experiment").start0.diff().dropna() >= 150).all()
                    score_set(
                        track,
                        split + f"_offset{off}",
                        mm,
                        {
                            k: pred[k][b]
                            for k in ["LGB", "FlatAlign", "Final", "Primary", "Nested2"]
                        },
                        collect,
                        refs,
                    )
        X, m, y, g, f = matrix(track, include_review)
        codes = (
            list(map(str, FOLDS))
            + ["".join(map(str, k)) for k in combinations(FOLDS, 2)]
            + (["0"] if include_review else [])
        )
        for code in codes:
            tr, va = masks(f, g, code)
            for key in ("base", "metric", "phys", "fine", "rot", "gate") + (
                ("flat",) if len(code) == 1 else ()
            ):
                with np.load(state(track, code, key)) as z:
                    assert np.array_equal(z["index"], np.flatnonzero(va))
            collect["partitions"].append(
                dict(
                    track=track,
                    excluded="ex" + code,
                    train=" ".join(map(str, np.unique(g[tr]))),
                    eval=" ".join(map(str, np.unique(g[va]))),
                    n_train=tr.sum(),
                    n_eval=va.sum(),
                )
            )
            if len(code) == 1:
                with np.load(state(track, code, "curve")) as a:
                    for key, v in a.items():
                        for epoch, loss in enumerate(v, 1):
                            collect["curves"].append(
                                dict(
                                    track=track,
                                    fold=code,
                                    branch=key[0],
                                    model=key[1:-3] if key.endswith("109") else key[1:-2],
                                    seed=109 if key.endswith("109") else int(key[-2:]),
                                    epoch=epoch,
                                    loss=loss,
                                )
                            )
    if loso:
        d = pd.read_csv(RES / "raw3_loso.csv")
        score_set(
            "raw3",
            "loso",
            d,
            {k: d[k].values - 1 for k in ["LGB", "FlatAlign", "Final"]},
            collect,
            ["LGB", "FlatAlign"],
        )
    for k, rows in collect.items():
        save(pd.DataFrame(rows), k)
    print(
        pd.DataFrame(collect["summary"])
        .query(
            "model in ['Final','LGB','Primary','Nested2','FlatAlign','FlatAug'] and not split.str.contains('offset')",
            engine="python",
        )[["track", "split", "model", "errors", "person", "acc", "worst", "dynamic", "sitstand"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main("--dev" not in sys.argv, "--no-loso" not in sys.argv)
