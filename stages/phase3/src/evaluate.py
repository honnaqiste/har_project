"""Generate cross-fitted predictions and evaluate modules I–III."""

from base import FOLDS, MODELS, TRACKS, COMBOS, RES, INP, matrix, save
from layers import fit, key, pool, majority, votes
from measures import (
    confusion,
    calibration,
    bins,
    risks,
    risk_curve,
    f1,
    mean_f1,
    select,
    paired,
    classify,
    nll,
)
from collections import defaultdict
import numpy as np
import pandas as pd


def make():
    params, thresholds, training = [], [], []
    for track in TRACKS:
        _, m, y, f = matrix(track)
        g = m.subject.to_numpy()
        store = {}
        for j in (*FOLDS, 0):
            print(track, "outer", j, flush=True)
            ex = (j,) if j else ()
            va, p, h, out, prob, sc, gate, par, lim, vals = fit(track, ex, y, f, g)
            context = dict(track=track, fold=j)
            params.append(dict(**context, **par))
            thresholds.extend(dict(**context, **r) for r in lim)
            training.extend(
                dict(**context, combo=key(k), subject_f1=v) for k, v in zip(COMBOS, vals)
            )
            for name, arrs in [
                ("b", dict(p=p, h=h + 1)),
                ("h", out),
                ("q", prob),
                ("s", sc),
                ("k", gate),
            ]:
                for k, x in arrs.items():
                    field = name + "_" + k
                    if field not in store:
                        store[field] = np.empty((len(m), *x.shape[1:]), dtype=x.dtype)
                    store[field][va] = x + 1 if name == "h" else x
        np.savez_compressed(RES / f"{track}_layers.npz", **store)
        scores = m.copy()
        scores["split"] = np.where(f > 0, "cv", "review")
        for k, x in store.items():
            if x.ndim == 1:
                scores[k] = x.astype("int8") if k.startswith("k_") else x
        scores["temp_conf"] = store["q_Temp"].max(1)
        scores["votes"] = votes(store["b_h"] - 1).max(1)
        save(track + "_windows", scores)
    save("parameters", params)
    save("thresholds", thresholds)
    save("internal_selection", training)


def read(track):
    m = pd.read_csv(RES / (track + "_windows.csv"))
    with np.load(RES / f"{track}_layers.npz") as z:
        store = {k: z[k] for k in z.files}
    return m, store


def read_group(z, prefix, take):
    return {k[2:]: v[take] for k, v in z.items() if k.startswith(prefix + "_")}


def summarize():
    rows = defaultdict(list)
    for track in TRACKS:
        m, z = read(track)
        for split in ("cv", "review"):
            print(track, split, flush=True)
            ix = m.split.to_numpy() == split
            sub = m[ix]
            y = sub.y.to_numpy() - 1
            g = sub.subject.to_numpy()
            ids = np.unique(g)
            base = z["b_p"][ix]
            h = z["b_h"][ix] - 1
            hyp = {k: v - 1 for k, v in read_group(z, "h", ix).items()}
            probs = read_group(z, "q", ix)
            sc = read_group(z, "s", ix)
            gates = read_group(z, "k", ix)
            soft = hyp["Soft"]
            wrong = y != soft
            ctx = dict(track=track, split=split)

            def put(name, **kwargs):
                rows[name].append(dict(**ctx, **kwargs))

            def delta(name, pairs, diff):
                put("contrasts", endpoint=name, comparison=pairs, **paired(diff))

            ref = hyp["SVM"]
            ref_p = np.array([f1(y[g == s], ref[g == s]) for s in ids])
            for k, a in hyp.items():
                cm = confusion(y, a)
                vals = []
                for s in ids:
                    mask = g == s
                    val = classify(y[mask], a[mask])
                    vals.append(val["f1"])
                    put("people", model=k, subject=s, n=int(mask.sum()), **val)
                put(
                    "models",
                    model=k,
                    **classify(y, a),
                    subject_f1=np.mean(vals),
                    worst_f1=min(vals),
                    corrected=np.sum((ref != y) & (a == y)),
                    introduced=np.sum((ref == y) & (a != y)),
                    sitstand=cm[3, 4] + cm[4, 3],
                    down=cm[2].sum() - cm[2, 2],
                )
                if k != "SVM":
                    delta("F1", k + "-SVM", np.array(vals) - ref_p)
                for c in range(6):
                    tp = cm[c, c]
                    recall = tp / cm[c].sum()
                    precision = tp / max(1, cm[:, c].sum())
                    put(
                        "class_metrics",
                        model=k,
                        label=c + 1,
                        precision=precision,
                        recall=recall,
                        f1=2 * tp / (cm[c].sum() + cm[:, c].sum()),
                        **{f"to{j + 1}": int(v) for j, v in enumerate(cm[c])},
                    )
            for c in COMBOS:
                a = pool(base, c).argmax(1)
                put(
                    "subsets",
                    combo=key(c),
                    size=len(c),
                    **classify(y, a),
                    subject_f1=mean_f1(y, a, g),
                )
            for i, k in enumerate(MODELS):
                h1 = h[:, i] != y
                without = pool(base, tuple(j for j in range(5) if j != i)).argmax(1)
                diff = [f1(y[g == s], soft[g == s]) - f1(y[g == s], without[g == s]) for s in ids]
                put(
                    "removal",
                    removed=k,
                    unique_correct=np.sum((~h1) & ((h != y[:, None]).sum(1) == 4)),
                    rescued_by_inclusion=((without != y) & ~wrong).sum(),
                    spoiled_by_inclusion=((without == y) & wrong).sum(),
                    **paired(diff),
                )
                for j, k2 in enumerate(MODELS):
                    h2 = h[:, j] != y
                    put(
                        "overlap",
                        a=k,
                        b=k2,
                        shared=(h1 & h2).sum(),
                        phi=np.corrcoef(h1, h2)[0, 1],
                        discordant=(h[:, i] != h[:, j]).mean(),
                    )
            for k, q in probs.items():
                put("calibration", method=k, **calibration(y, q))
                for b in bins(y, q, 10):
                    put("reliability", method=k, **b)
                dif = []
                for s in ids:
                    mask = g == s
                    put("cal_people", method=k, subject=s, **calibration(y[mask], q[mask]))
                    dif.append(nll(y[mask], q[mask]) - nll(y[mask], probs["Soft"][mask]))
                if k != "Soft":
                    delta("NLL", k + "-Soft", dif)
            # Compare ranking with a random order in expectation and a truth-aware lower bound.
            sc.update(Random=np.zeros(len(y)), Oracle=wrong.astype(int))
            for k, v in sc.items():
                put("detection", method=k, **risks(wrong, v))
                rr = risk_curve(wrong, v)
                for rank in np.unique(np.ceil(np.arange(1, 1001) / 1000 * len(v)).astype(int)):
                    put(
                        "risk_curve", method=k, rank=rank, coverage=rank / len(y), risk=rr[rank - 1]
                    )
                if k != "Vote":
                    delta(
                        "AURC",
                        k + "-Vote",
                        [
                            risk_curve(wrong[g == s], v[g == s]).mean()
                            - risk_curve(wrong[g == s], sc["Vote"][g == s]).mean()
                            for s in ids
                        ],
                    )
                for s in ids:
                    mask = g == s
                    put("detection_people", method=k, subject=s, **risks(wrong[mask], v[mask]))
            for k, mask in gates.items():
                meth, goal = k.split("_")
                opt = dict(method=meth, target=int(goal))
                put("policies", **opt, **select(y, soft, mask))
                for group, labels in [("subject", g), ("true", y + 1), ("pred", soft + 1)]:
                    for val in np.unique(labels):
                        use = labels == val
                        put(
                            "coverage_groups",
                            **opt,
                            group=group,
                            id=int(val),
                            **select(y[use], soft[use], mask[use]),
                        )
            v = votes(h)
            for count in (2, 3, 4, 5):
                use = v.max(1) == count
                if use.any():
                    put(
                        "blind",
                        votes=count,
                        n=use.sum(),
                        all_wrong=(h[use] != y[use, None]).all(1).sum(),
                        softwrong=wrong[use].sum(),
                        svmwrong=(ref[use] != y[use]).sum(),
                        missed_by_gap=(wrong & use & gates["Gap_90"]).sum(),
                        temp=probs["Temp"][use].max(1).mean(),
                    )
            for i in np.where((v.max(1) == 5) & (v.argmax(1) != y))[0]:
                put(
                    "blind_windows",
                    row=int(sub.row.iloc[i]),
                    subject=g[i],
                    true=y[i] + 1,
                    answer=v[i].argmax() + 1,
                    temp=probs["Temp"][i].max(),
                    gap_kept=int(gates["Gap_90"][i]),
                )
            if track == "uci" and split == "review":
                repo = pd.read_csv(INP / "predictions.csv")
                assert np.array_equal(repo.true, y + 1) and np.array_equal(repo.subject, g)
                assert np.array_equal(repo.test_row, sub.row)
                orig = repo.iloc[:, 3:8].to_numpy() - 1
                for k, u in [("archive", orig), ("refit", h)]:
                    for j, a in enumerate([*u.T, majority(u)]):
                        put(
                            "replication",
                            origin=k,
                            model=(MODELS + ["Hard"])[j],
                            **classify(y, a),
                            disagreements=(a != ([*orig.T, majority(orig)][j])).sum(),
                        )
                for mode in (3, 4, 5):
                    v = votes(orig)
                    sel = v.max(1) >= mode if mode > 3 else np.ones(len(y), bool)
                    put("historical", minvotes=mode, **select(y, majority(orig), sel))
    for k, items in rows.items():
        save(k, items)


if __name__ == "__main__":
    import sys

    if "summary" not in sys.argv:
        make()
    summarize()
