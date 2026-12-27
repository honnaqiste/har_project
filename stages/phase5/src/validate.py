"""Data route, partition, projection, archive, and exported model audits."""

import numpy as np
import pandas as pd
from itertools import combinations
from scipy.spatial.transform import Rotation
from data import matrix, masks, state
from choose import load_lock
from prepare import DATA, RES, ROOT, TRACKS, writej, load, joined, extract
from spectrum import recover, SLOTS, transform, cross
from predict import load_model, predict
from evaluate import report


def verify():
    replay = []
    audit = []
    folds = []
    rows = []
    example = ROOT / "examples"
    example.mkdir(exist_ok=True)
    for track in TRACKS:
        lock = load_lock(track)
        X, m, y, g, f = matrix(track, True)
        for e in list("012345") + ["".join(s) for s in combinations("12345", 2)]:
            tr, va = masks(f, g, e)
            assert not set(g[tr]) & set(g[va])
            assert np.all(f[tr] != 0)
            with np.load(state(track, e, "ref")) as z:
                assert np.array_equal(z["index"], np.where(va)[0])
            folds.append(
                dict(
                    track=track,
                    excluded="E" + e,
                    train=len(g[tr]),
                    test=len(g[va]),
                    ntrain=len(set(g[tr])),
                    ntest=len(set(g[va])),
                    fit_people=" ".join(map(str, np.unique(g[tr]))),
                    test_people=" ".join(map(str, np.unique(g[va]))),
                )
            )
            if len(e) == 1:
                for rule in lock[e].values():
                    assert set(rule["roster"]) == set(g[tr])
        for split, name in [("train", "cv"), ("test", "review")]:
            x, meta, _ = load(track, split)
            w = np.load(DATA / f"windows_{split}.npy") if track == "raw3" else joined(split)[2]
            v = np.load(DATA / f"{track}_{split}_spec.npy")
            assert w.shape == (len(x), 150, 6) and x.shape == v.shape == (len(w), 561)
            assert np.isfinite(v).all() and np.isfinite(w).all()
            i = np.linspace(0, len(x) - 1, 32, dtype=int)
            r = Rotation.from_rotvec([-0.3, 0.7, 0.4]).as_matrix()
            wr = (w[i].reshape(-1, 3) @ r.T).reshape(len(i), 150, 6)
            a = cross(wr)[0]
            b = v[i][:, SLOTS]
            assert np.allclose(a, b, rtol=1e-8, atol=1e-10)
            maxerr = abs(recover(v) - x).max()
            assert maxerr < 1e-9
            audit.append(
                dict(
                    track=track,
                    split=name,
                    windows=len(v),
                    width=v.shape[1],
                    reconstruction=maxerr,
                    rotation=float(np.max(abs(a - b) / (1 + abs(b)))),
                    rotation_windows=len(i),
                    repeats=len(v) - len(np.unique(v, axis=0)),
                    missing=int(np.isnan(v).sum()),
                )
            )
            p = pd.read_csv(RES / f"{track}_{name}_windows.csv")
            h = pd.read_csv(ROOT / f"inputs/{track}_{name}_p4.csv")
            for k in h:
                assert np.array_equal(h[k], p[k]), k
            pred = pd.read_csv(RES / f"{track}_{name}_all.csv")
            tab = pd.read_csv(RES / "summary.csv")
            group = tab[(tab.track == track) & (tab.split == name)].set_index("model")
            assert set(pred) == set(group.index)
            for k in pred:
                a = report(p.y.to_numpy() - 1, pred[k].to_numpy() - 1, p.subject.to_numpy())
                for col, value in a.items():
                    assert np.isclose(group.loc[k, col], value, atol=1e-12)
                assert pred[k].between(1, 6).all()
            for k in [
                "Fixed",
                "Spectrum",
                "Nested",
                "VNested",
                "Final",
                "FlatAlign",
                "FlatAug",
                "sCross",
                "VFlat",
            ]:
                assert np.array_equal(p[k], pred[k])
                cm = (
                    pd.crosstab(p.y, p[k])
                    .reindex(index=range(1, 7), columns=range(1, 7), fill_value=0)
                    .to_numpy()
                )
                assert cm.sum() == len(v)
            for seed in ["FlatAlign", "FlatAug", "Final", "LGB"]:
                rows.append(
                    dict(
                        track=track,
                        split=name,
                        model=seed,
                        count=len(h),
                        mismatch=int((h[seed] != p[seed]).sum()),
                    )
                )
            if split == "train":
                continue
            with np.load(RES / f"{track}_{name}_scores.npz") as cached:
                for key, original, V in [("Fixed", True, x), ("Spectrum", False, v)]:
                    model = load_model(track, original)
                    actual = np.vstack(
                        [predict(model, V[start : start + 384]) for start in range(0, len(V), 384)]
                    )
                    diff = np.abs(cached[key] - actual)
                    errors = int(np.sum(actual.argmax(1) + 1 != p[key].to_numpy()))
                    np.testing.assert_array_equal(actual.argmax(1) + 1, p[key].to_numpy())
                    fresh = extract(w[i])[0] if original else transform(w[i])
                    by_window = predict(model, fresh)
                    one = np.vstack([predict(model, row[None]) for row in fresh[:3]])
                    single_delta = float(abs(one - by_window[:3]).max())
                    assert np.array_equal(by_window.argmax(1), actual[i].argmax(1))
                    assert single_delta < 1e-4
                    replay.append(
                        dict(
                            track=track,
                            model=key,
                            n=len(V),
                            mismatch=errors,
                            max_score_diff=float(diff.max()),
                            batch_single_max=single_delta,
                            raw_checked=len(i),
                        )
                    )
                    print(track, key, replay[-1], flush=True)
                    del model
            # Deliberately provide a review sample, never an in-training example.
            idx = (
                int(np.flatnonzero((p.Final != p.y) & (p.Spectrum == p.y))[0])
                if np.any((p.Final != p.y) & (p.Spectrum == p.y))
                else 0
            )
            np.savetxt(example / f"{track}_150x6.csv", w[idx], delimiter=",")
            np.savetxt(example / f"{track}_original.csv", x[[idx]], delimiter=",")
            np.savetxt(example / f"{track}_s561.csv", v[[idx]], delimiter=",")
            writej(
                example / f"{track}.json",
                {
                    k: int(p.iloc[idx][k])
                    for k in ["row", "subject", "y", "FlatAlign", "Final", "Fixed", "Spectrum"]
                },
            )
    pd.DataFrame(folds).to_csv(RES / "partitions.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "baseline_check.csv", index=False)
    pd.DataFrame(replay).to_csv(RES / "replay.csv", index=False)
    pd.DataFrame(audit).to_csv(RES / "input_check.csv", index=False)
    s = pd.read_csv(RES / "seeds.csv")
    q = pd.read_csv(RES / "raw3_cv_windows.csv")
    for k, name in [
        ("seed_410_659", "Final"),
        ("Fixed_410", "Fixed"),
        ("Spectrum_410", "Spectrum"),
    ]:
        assert np.array_equal(s[k], q[name])
    print("Completed audits of all routes and selections.")


if __name__ == "__main__":
    verify()
