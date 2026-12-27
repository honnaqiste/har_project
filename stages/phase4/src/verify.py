"""Recompute evidence from the published predictions without access to training caches."""

from tempfile import TemporaryDirectory
from pathlib import Path
from argparse import ArgumentParser
import json
import itertools
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import prepare
from prepare import ROOT, RES, TRACKS, digest
from features import extract
from predict import predict, load_model
from metric import init, lossgrad, LOSSES


def check_hash(path):
    for line in path.read_text().splitlines():
        h, f = line.split("  ", 1)
        assert digest(ROOT / f) == h, f


def stats():
    summary = pd.read_csv(RES / "summary.csv")
    pairs = pd.read_csv(RES / "pairs.csv")
    assert not summary.duplicated(["track", "split", "model"]).any()
    assert not pairs.duplicated(["track", "split", "baseline", "model"]).any()
    ref = pd.read_csv(ROOT / "inputs/phase3_LGB.csv")
    n = 0
    for track, split in itertools.product(TRACKS, ["cv", "review"]):
        frame = pd.read_csv(RES / f"{track}_{split}_windows.csv")
        y, g = frame.y.values, frame.subject.values
        assert len(np.unique(g)) == (21 if split == "cv" else 9)
        assert np.isin(y, range(1, 7)).all()
        q = summary[(summary.track == track) & (summary.split == split)]
        assert len(q) > 80
        if track == "raw3":
            old = ref[ref.split == split]
            assert np.array_equal(frame.LGB.values, old.h_LGB.values)
            for key in old.columns[:-1]:
                assert np.array_equal(old[key].values, frame[key].values)
            assert np.all(frame.stop0 - frame.start0 == 150)
            assert (frame.start0 >= frame.segment_start).all() and (
                frame.stop0 <= frame.segment_end
            ).all()
        else:
            assert np.array_equal(frame.next_row, frame.row + 1)
        with np.load(RES / f"{track}_{split}_scores.npz") as z:
            for k, v in z.items():
                assert (
                    v.shape == (len(y), 6)
                    and np.isfinite(v).all()
                    and np.allclose(v.sum(1), 1, atol=2e-6)
                )
                assert np.array_equal(v.argmax(1) + 1, frame[k])
        for row in q.itertuples():
            h = frame[row.model].values
            assert (
                np.isin(h, range(1, 7)).all() and row.n == len(y) and (y != h).sum() == row.errors
            )
            assert abs(row.acc - (h == y).mean()) < 1e-10
            assert abs(row.pooled - f1_score(y, h, average="macro")) < 1e-10
            if row.model in ("LGB", "Final", "Primary", "Nested2", "FlatAlign", "FlatAug"):
                scores = [f1_score(y[g == u], h[g == u], average="macro") for u in np.unique(g)]
                assert abs(row.person - np.mean(scores)) < 1e-10
                assert abs(row.worst - min(scores)) < 1e-10
            n += 1
        for row in pairs[(pairs.track == track) & (pairs.split == split)].itertuples():
            h = frame[row.model].values
            a = frame[row.baseline].values
            assert ((a != y) & (h == y)).sum() == row.correct
            assert ((a == y) & (h != y)).sum() == row.hurt
            assert row.up + row.down + row.tied == len(np.unique(g))
            assert row.lo <= row.hi
        for tag in ("primary", "extended"):
            rec = json.loads((RES / f"{track}_{tag}_lock.json").read_text())
            d = pd.read_csv(RES / f"{track}_{tag}_inner.csv")
            fold = pd.read_csv(ROOT / "inputs/subject_folds.csv").set_index("subject").fold
            assert ((d.subject.map(fold) == d.inner) & (d.inner != d.outer)).all()
            for e in range(6):
                sub = d[d.outer == e]
                assert set(sub.subject) == set(fold[fold != e].index)
                for node in ("d", "s"):
                    means = sub[sub.node == node].groupby("model").f1.mean()
                    assert set(means.index) == set(rec["candidates"])
                    # Records are rounded to 12 significant digits.
                    assert abs(means[rec["winners"][str(e)][node]] - means.max()) < 2.0e-10
    part = pd.read_csv(RES / "partitions.csv")
    assert len(part) == 32
    for row in part.itertuples():
        tr = set(map(int, row.train.split()))
        va = set(map(int, row.eval.split()))
        assert not tr & va
        folds = pd.read_csv(ROOT / "inputs/subject_folds.csv").set_index("subject").fold
        assert tr == set(folds[~folds.isin([int(c) for c in row.excluded[2:]])].index)
        assert tr | va == (set(range(1, 31)) if row.excluded == "ex0" else set(folds.index))
    for filename in ("raw3_loso", "sensitivity_windows"):
        d = pd.read_csv(RES / f"{filename}.csv")
        raw = ref[ref.split == "cv"]
        for k in ("subject", "row", "y"):
            assert np.array_equal(d[k], raw[k])
        if filename == "raw3_loso":
            for k in ("Final", "LGB", "FlatAlign"):
                assert (d[k] != d.y).sum() == summary.query(
                    "split=='loso' and model==@k"
                ).errors.iloc[0]
        else:
            for a in pd.read_csv(RES / "sensitivity.csv").itertuples():
                assert (d[f"seed_{a.multi}_{a.pitch}"] != d.y).sum() == a.errors
    return n


def grads():
    r = np.random.default_rng(42)
    x = r.normal(size=(12, 6))
    g = np.repeat(np.arange(4), 3)
    y = np.tile([0, 1, 2], 4)
    p = [a.astype(float) for a in init(r, 6, 3)]
    dif = []
    for kind in LOSSES:
        loss, grad = lossgrad(p, x, y, g, kind)
        for _ in range(5):
            w = [r.normal(size=a.shape) for a in p]

            def value(h):
                return lossgrad([a + h * b for a, b in zip(p, w)], x, y, g, kind)[0]

            dif.append(
                float(
                    abs(
                        (value(1e-6) - value(-1e-6)) / 2e-6
                        - sum((a * b).sum() for a, b in zip(w, grad))
                    )
                )
            )
    assert max(dif) < 1e-6
    return max(dif)


def replay():
    original = prepare.RES, prepare.DATA, prepare.FIG
    report = {}
    with TemporaryDirectory() as t:
        prepare.RES, prepare.DATA, prepare.FIG = [
            Path(t) / s for s in ("results", "cache", "figures")
        ]
        try:
            prepare.download()
            ids = prepare.official()
            prepare.raw(ids)
            for split in ("train", "test"):
                x, d, join = prepare.build(split)
                assert json.loads((RES / "bridge_join.json").read_text())[split] == join
                prepare.save(
                    "bridge", split, x, d, pd.read_csv(RES / "bridge_features.csv").name.tolist()
                )
            for track in TRACKS:
                assert json.loads((RES / "audit.json").read_text())[track] == prepare.audit(track)
                z = load_model(track)
                X, m, _ = prepare.load(track, "test")
                p, v = predict(z, X)
                f = pd.read_csv(RES / f"{track}_review_windows.csv")
                assert (p.argmax(1) + 1 == f.LGB.values).all()
                assert (v.argmax(1) + 1 == f.Final.values).all()
                assert np.array_equal(m.row, f.row)
                idx = np.random.default_rng(211).permutation(len(m))[:32]
                assert np.allclose(predict(z, X[idx])[1], v[idx], atol=1e-10)
                for j in idx[:3]:
                    assert np.allclose(predict(z, X[j : j + 1])[1], v[j : j + 1], atol=1e-9)
                for bad in (np.zeros((1, 560)), np.full((1, 561), np.nan)):
                    try:
                        predict(z, bad)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("bad model input")
                with np.load(RES / f"{track}_review_scores.npz") as archive:
                    delta = float(np.max(abs(v - archive["Final"])))
                    assert delta < 1e-5
                report[track] = dict(n=len(m), changed=0, max_score_delta=delta)
            w = np.load(prepare.DATA / "windows_test.npy")
            a, _ = extract(w[:1])
            b, _ = extract(w[:4])
            assert np.allclose(a[0], b[0], atol=1e-10)
        finally:
            prepare.RES, prepare.DATA, prepare.FIG = original
    return report


def main():
    parser = ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run verification without -O")
    check_hash(ROOT / "inputs/plan.sha256")
    check_hash(ROOT / "inputs/first_round.sha256")
    if not a.fresh:
        check_hash(ROOT / "inputs/review_lock.sha256")
    for bad in (np.zeros((1, 128, 6)), np.zeros((1, 150, 3)), np.full((1, 150, 6), np.nan)):
        try:
            extract(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("bad raw input")
    rep = dict(
        metrics_checked=stats(),
        gradient_max_abs=grads(),
        fold_partitions=32,
        reference_mismatches=0,
    )
    if a.replay:
        rep["replay"] = replay()
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
