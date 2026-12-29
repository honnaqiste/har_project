"""Read-only evidence checks independent of cached models, from arrays back to tables."""

from pathlib import Path
from itertools import combinations
import json
import numpy as np
from numpy.testing import assert_allclose as near
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, average_precision_score, log_loss
from provenance import verify as provenance

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def read(k):
    return pd.read_csv(RES / (k + ".csv"))


def f1(y, h):
    return f1_score(y, h, labels=range(1, 7), average="macro", zero_division=0)


def check(x, a):
    near(x, a, atol=1e-10, rtol=1e-9)


def tracks(t, n, r):
    print("checking", t, flush=True)
    z = np.load(RES / f"{t}_layers.npz")
    m = read(t + "_windows")
    f = m.fold.to_numpy()
    g = m.subject.to_numpy()
    y = m.y.to_numpy()
    train = f > 0
    assert n == train.sum() and r == (~train).sum()
    assert (
        set(g[train]).isdisjoint(g[~train])
        and len(set(g[train])) == 21
        and len(set(g[~train])) == 9
    )
    assert np.array_equal(f == 0, m.split == "review")
    folds = pd.read_csv(ROOT / "inputs" / "subject_folds.csv").set_index("subject")
    check(f[train], folds.loc[g[train]].fold.to_numpy())
    if t == "raw3":
        assert ((m.stop0 - m.start0) == 150).all() and (m.stop0 <= m.segment_end).all()
        assert (m.start0 - m.segment_start == 75 * m.offset_index).all()
        assert (m.groupby("experiment").subject.nunique() == 1).all()
    arr = z["b_p"]
    check(arr.sum(2), 1)
    assert (arr >= 0).all()
    q = arr.mean(1)
    check(z["q_Soft"], q)
    check(m.h_Soft, q.argmax(1) + 1)
    check(m.h_Soft, z["q_Temp"].argmax(1) + 1)
    check(m.temp_conf, z["q_Temp"].max(1))
    h = z["b_h"]
    check(m[["h_SVM", "h_LR", "h_LGB", "h_RF", "h_KNN"]].values, h)
    vote = np.stack([(h == i).sum(1) for i in range(1, 7)], 1)
    check(vote.max(1), m.votes)
    check(np.where(vote.max(1) > 2, vote.argmax(1) + 1, h[:, 0]), m.h_Hard)
    check(1 - np.diff(np.sort(q)[:, -2:], axis=1).ravel(), m.s_Gap)
    for row in read("fits").query("track==@t").itertuples():
        held = [int(k) for k in str(row.excluded)]
        va = np.isin(f, held)
        tr = train & ~va
        assert (tr.sum(), va.sum()) == (row.n_train, row.n_eval)
        assert set(g[tr]) == set(map(int, row.train.split())) and set(g[va]) == set(
            map(int, row.evaluate.split())
        )
        assert set(g[tr]).isdisjoint(g[va])
    assert read("fits").query("track==@t").excluded.nunique() == 26
    for row in read("parameters").query("track==@t").itertuples():
        mask = f == row.fold
        w = np.array([row.SVM, row.LR, row.LGB, row.RF, row.KNN])
        check(w.sum(), 1)
        check((arr[mask] * w[None, :, None]).sum(1).argmax(1) + 1, m.h_Weighted[mask])
        v = q[mask] ** (1 / row.temperature)
        check(v / v.sum(1, keepdims=True), z["q_Temp"][mask])
        sub = read("internal_selection")
        a = sub[(sub.track == t) & (sub.fold == row.fold)]
        assert (
            len(a) == 31
            and a[a.combo == row.chosen].subject_f1.iloc[0] >= a.subject_f1.max() - 1e-10
        )
    for row in read("thresholds").query("track==@t").itertuples():
        mask = f == row.fold
        lim = np.array([row.c1, row.c2, row.c3, row.c4, row.c5, row.c6])[m.h_Soft[mask] - 1]
        risk = z["s_" + ("Gap" if row.method == "ByClass" else row.method)][mask]
        field = f"k_{row.method}_{row.target}"
        check(z[field][mask], m[field][mask])
        assert np.all((risk <= lim) == z[field][mask])
    for split, ix in [("cv", train), ("review", ~train)]:

        def block(k):
            df = read(k)
            return df[(df.track == t) & (df.split == split)]

        ids = np.unique(g[ix])
        for row in block("models").itertuples():
            a = m["h_" + row.model].to_numpy()
            stats = block("class_metrics")
            cm = stats[stats.model == row.model][["to" + str(j) for j in range(1, 7)]].to_numpy()
            check(cm, confusion_matrix(y[ix], a[ix]))
            assert (y[ix] != a[ix]).sum() == row.errors
            check(f1(y[ix], a[ix]), row.f1)
            check(np.mean([f1(y[g == s], a[g == s]) for s in ids]), row.subject_f1)
            assert row.errors == int((y[ix] != h[ix, 0]).sum()) - row.corrected + row.introduced
        combos = list(block("subsets").itertuples())
        assert len(combos) == 31
        for row, c in zip(combos, [c for n1 in range(1, 6) for c in combinations(range(5), n1)]):
            a = arr[ix][:, list(c)].mean(1).argmax(1) + 1
            assert int((a != y[ix]).sum()) == row.errors
            check(row.f1, f1(y[ix], a))
        for row in block("calibration").itertuples():
            p = z["q_" + row.method][ix]
            check(p.sum(1), 1)
            v = np.maximum(1e-15, p)
            check(row.nll, log_loss(y[ix], v / v.sum(1, keepdims=True)))
            check(row.brier, np.sum((np.eye(6)[y[ix] - 1] - p) ** 2) / len(p))
        err = y != m.h_Soft.to_numpy()
        for row in block("detection").itertuples():
            if row.method not in ["Oracle", "Random"]:
                check(row.ap, average_precision_score(err[ix], z["s_" + row.method][ix]))
        for row in block("policies").itertuples():
            k = z[f"k_{row.method}_{row.target}"] & ix
            assert k.sum() == row.accepted and (err & k).sum() == row.accepted_errors
            check(row.risk, err[k].mean())
        assert len(block("blind_windows")) == ((m.votes == 5) & err & ix).sum()
    if t == "uci":
        ref = pd.read_csv(ROOT / "inputs" / "predictions.csv")
        check(ref.true, y[~train])
        check(ref.subject, g[~train])
        for j, r0 in enumerate(read("replication").query("origin=='refit'").iloc[:5].itertuples()):
            assert (ref.iloc[:, j + 3].to_numpy() != h[~train, j]).sum() == r0.disagreements
    print(
        "base layers, folds, thresholds, confusion matrices, probabilities, error counts and 31 soft subsets OK"
    )


def stress():
    z = np.load(RES / "stress_predictions.npz")
    g = np.load(RES / "guard.npz")
    rec = read("recovery_windows")
    m = read("raw3_windows")
    y = m.y.to_numpy()
    check(y, z["y"])
    check(m.subject, z["subject"])
    check(z["fold"], m.fold)
    check(z["soft"].sum(2), 1)
    check(z["soft"][0], np.load(RES / "raw3_layers.npz")["q_Soft"])
    check(g["keep"][0, :, 0], m.k_Gap_90)
    check(z["lr"][0, :, 0], m.h_LR)
    check(rec.clean_flag, 0)
    assert len(z["scenario"]) == 37 and z["soft"].shape == (37, 8693, 6)
    assert np.array_equal(read("perturbations").scenario.to_numpy()[3:], z["scenario"][1:])
    check(1 - np.diff(np.sort(z["soft"])[:, :, -2:], axis=2)[:, :, 0], z["gap"])
    alarms = read("stress_alarms").set_index(["split", "scenario"])
    guards = read("guard_cases").set_index(["split", "scenario", "method"])
    cases = read("stress_cases").set_index(["split", "scenario", "model"])
    rs = read("recovery").set_index(["split", "scenario"])
    for i, k in enumerate(z["scenario"]):
        a = z["soft"][i].argmax(1) + 1
        for split in ["cv", "review"]:
            ix = m.split.to_numpy() == split
            for name, p in zip(["plain", "rotation", "noise", "joint", "Soft"], [*z["lr"][i].T, a]):
                r = cases.loc[(split, k, name)]
                assert (y[ix] != p[ix]).sum() == r.errors
                check(r.f1, f1(y[ix], p[ix]))
            for j, kind in enumerate(["Gap", "Support", "Hybrid"]):
                r = guards.loc[(split, k, kind)]
                keep = ix & g["keep"][i, :, j]
                assert keep.sum() == r.accepted and (a[keep] != y[keep]).sum() == r.accepted_errors
                if j == 0:
                    check(r.risk, alarms.loc[(split, k)].risk)
            if k.startswith("lost"):
                ids = m.subject[ix].unique()
                check(
                    rs.loc[(split, k)].Spare,
                    np.mean([f1(y[m.subject == s], rec[k][m.subject == s]) for s in ids]),
                )
    print("all 37 scenarios × 8,693 rows, fallback and support policies OK")


def supplements():
    audit = read("label_audit")
    assert len(audit) == 12 and audit.replaced.sum() == 18992 and (audit.changed == 0).all()
    for t in ["raw3", "uci"]:
        z = np.load(RES / (t + "_lgb.npz"))
        m = read(t + "_windows")
        h = m.h_LGB.to_numpy()
        check(z["q"].sum(1), 1)
        check(z["q"].argmax(1) + 1, h)
        for r in read("strong").query("track==@t and model=='LGB'").itertuples():
            ix = m.split.to_numpy() == r.split
            assert z["keep"][ix].sum() == r.accepted
            assert ((h != m.y.to_numpy()) & ix & z["keep"]).sum() == r.accepted_errors
            check(log_loss(m.y[ix], np.maximum(z["q"][ix], 1e-15)), r.nll)
    d = read("stress_people")
    for part in ("cv", "review"):
        a = d[d.split == part].groupby(["kind", "level", "subject", "model"]).f1.mean().unstack()
        gain = a.joint - a.plain
        v = gain.loc[("rotation", 30)]
        clean = gain.loc[("clean", 0)]
        trials = (
            read("net_robustness").query("split==@part and kind=='rotation' and level==30").iloc[0]
        )
        check((v - clean).mean(), trials["mean"])
        for k in ("plain", "rotation", "noise", "joint", "Soft"):
            summary = read("stress_summary").query("split==@part").set_index(["kind", "level"])
            check(a[k].groupby(level=["kind", "level"]).mean().loc[summary.index], summary[k])
    print("strong singleton, label-swap audit and robustness adjusted for clean gain OK")


if __name__ == "__main__":
    assert __debug__
    print("Git object and UCI archive checks:", len(provenance()))
    for t, n, r in [("raw3", 6191, 2502), ("uci", 7352, 2947)]:
        tracks(t, n, r)
    stress()
    supplements()
    print(json.dumps(dict(status="PASS", participants=30, windows=18992, stress_records=321641)))
