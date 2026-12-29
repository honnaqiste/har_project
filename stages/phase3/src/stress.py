"""Module IV. Keep the clean fold models and policies fixed across perturbations."""

from base import (
    DATA,
    RES,
    FOLDS,
    matrix,
    classifiers,
    scaled_lr,
    predict,
    runpool,
    raw_scores,
    save,
)
from stress_inputs import AUG, scenarios
from layers import temp, signals
from measures import classify, paired, calibration, select, risks
import numpy as np
import pandas as pd


def fit_lr(X, y, tr, variant):
    if variant == "plain":
        return scaled_lr().fit(X[tr], y[tr])
    aug = np.load(DATA / f"z_aug_{variant}.npy", mmap_mode="r")
    idx = np.flatnonzero(tr)
    assert idx.max() < len(aug)
    # Matching sum of sample weights gives LR the same effective regularization.
    return scaled_lr().fit(
        np.vstack([X[idx], aug[idx]]),
        np.tile(y[idx], 2),
        logisticregression__sample_weight=np.full(2 * len(idx), 0.5),
    )


def worker(j):
    X, m, y, f = matrix("raw3")
    tr = (f > 0) & (f != j)
    va = f == j
    assert set(m.subject[tr]).isdisjoint(m.subject[va])
    models = classifiers()
    for model in models:
        model.fit(X[tr], y[tr])
    students = [fit_lr(X, y, tr, k) for k in AUG]
    arr = []
    for name, kind, d, a, s in scenarios():
        z = X[va] if name == "clean" else np.load(DATA / f"z_{name}.npy", mmap_mode="r")[va]
        p, h = predict(models, z)
        q = p.mean(1)
        gp = signals(p, h)["Gap"]
        ys = np.stack([h[:, 1], *[clf.predict(z) for clf in students]], axis=1)
        arr.append(np.column_stack([q, gp, ys]))
        print(j, name, flush=True)
    np.save(DATA / f"stress_{j}.npy", np.array(arr))


def assemble():
    _, m, y, f = matrix("raw3")
    A = np.empty((len(list(scenarios())), len(y), 11))
    for j in (*FOLDS, 0):
        ix = f == j
        A[:, ix, :] = np.load(DATA / f"stress_{j}.npy")
        p, h, _ = raw_scores("raw3", f, (j,) if j else ())
        # Independent refit including all five classifiers.
        assert np.allclose(A[0, ix, :6], p.mean(1), rtol=1e-9, atol=1e-12)
        assert np.array_equal(A[0, ix, 7], h[:, 1])
    assert np.isfinite(A).all()
    np.savez_compressed(
        RES / "stress_predictions.npz",
        soft=A[:, :, :6],
        gap=A[:, :, 6],
        lr=A[:, :, 7:].astype("int8") + 1,
        subject=m.subject,
        fold=f,
        y=y + 1,
        scenario=[s[0] for s in scenarios()],
    )


def summarize():
    a = np.load(RES / "stress_predictions.npz")
    y = a["y"] - 1
    f = a["fold"]
    g = a["subject"]
    th = pd.read_csv(RES / "thresholds.csv")
    th = th[(th.track == "raw3") & (th.method == "Gap") & (th.target == 90)].set_index("fold")
    t = pd.read_csv(RES / "parameters.csv").query("track=='raw3'").set_index("fold")
    lim = th.c1.loc[f].to_numpy()
    T = t.temperature.loc[f].to_numpy()
    stats, persons, safety, pairs, cls = [], [], [], [], []
    for i, (name, kind, d, axis, s) in enumerate(scenarios()):
        q = a["soft"][i]
        qt = temp(q, T[:, None])
        gap = a["gap"][i]
        keep = gap <= lim
        pred = q.argmax(1)
        confident = qt.max(1) >= 0.9
        for part, ix in [("cv", f > 0), ("review", f == 0)]:
            key = dict(split=part, scenario=name, kind=kind, level=d, axis=axis, rep=s)
            ids = np.unique(g[ix])
            cal = calibration(y[ix], qt[ix])
            safety.append(
                dict(
                    **key,
                    **select(y[ix], pred[ix], keep[ix]),
                    high=int(confident[ix].sum()),
                    highwrong=int(((pred != y) & confident & ix).sum()),
                    nll=cal["nll"],
                    ece=cal["ece10"],
                    aurc=risks(y[ix] != pred[ix], gap[ix])["aurc"],
                )
            )
            for k, h in zip(["plain", *AUG, "Soft"], [*list(a["lr"][i].T - 1), pred]):
                scores = []
                for j in ids:
                    row = g == j
                    r = classify(y[row], h[row])
                    scores.append(r["f1"])
                    persons.append(dict(**key, model=k, subject=j, **r))
                stats.append(
                    dict(**key, model=k, **classify(y[ix], h[ix]), subject_f1=np.mean(scores))
                )
                for c in range(6):
                    row = ix & (y == c)
                    cls.append(
                        dict(
                            **key,
                            model=k,
                            label=c + 1,
                            recall=(h[row] == c).mean(),
                            n=int(row.sum()),
                        )
                    )
    df = save("stress_people", persons)
    save("stress_cases", stats)
    save("stress_alarms", safety)
    save("stress_classes", cls)
    # Average trials within person first. The same recording is never counted as multiple subjects.
    by = ["split", "kind", "level"]
    z = df.groupby(by + ["subject", "model"]).f1.mean().unstack()
    z["interaction"] = z.joint - z.noise - z.rotation + z.plain
    for key, block in z.groupby(level=by):
        for k in ["joint", "rotation", "noise", "Soft", "interaction"]:
            d = block[k] if k == "interaction" else block[k] - block.plain
            pairs.append(dict(**dict(zip(by, key)), model=k, **paired(d)))
    save("stress_contrasts", pairs)
    save("stress_summary", z.groupby(level=by).mean().reset_index())


if __name__ == "__main__":
    import sys

    if "predict" in sys.argv:
        runpool(worker, (0, *FOLDS))
    if "assemble" in sys.argv:
        assemble()
    if "summarize" in sys.argv:
        summarize()
