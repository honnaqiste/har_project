"""Exploratory zero-channel fallback. Detector sees only raw values."""

from base import DATA, RES, matrix, scaled_lr, runpool, save
from measures import paired, classify
from stress_inputs import scenarios
import numpy as np


def detect(w):
    fault = (w == 0).all(1)
    return np.where(fault.sum(1) > 1, -1, np.where(fault.any(1), fault.argmax(1) + 1, 0))


def one(k):
    X, m, y, f = matrix("raw3")
    w = np.concatenate([np.load(DATA / f"windows_{s}.npy") for s in ["train", "test"]])
    name = [s[0] for s in scenarios() if s[1] == "lost"][k]
    w[:, :, k] = 0
    flag = detect(w)
    # Recomputed 561 columns after zeroing, identical recipe at training and evaluation.
    z = np.load(DATA / f"z_{name}.npy")
    pred = np.full(len(y), -1)
    for j in range(6):
        tr = (f > 0) & (f != j)
        va = f == j
        assert set(m.subject[va]).isdisjoint(m.subject[tr])
        assert (flag[va] == k + 1).all()
        pred[va] = scaled_lr().fit(z[tr], y[tr]).predict(z[va])
    assert (pred >= 0).all()
    return name, pred, flag


def main():
    w = np.concatenate([np.load(DATA / f"windows_{s}.npy") for s in ["train", "test"]])
    fault = detect(w)
    assert not fault.any()
    data = np.load(RES / "stress_predictions.npz")
    y = data["y"] - 1
    f = data["fold"]
    g = data["subject"]
    rows = []
    preds = dict(subject=g, fold=f, y=y + 1, clean_flag=fault)
    for name, pred, flag in runpool(one, range(6)):
        i = np.flatnonzero(data["scenario"] == name)[0]
        preds[name] = pred + 1
        for a, b in [("cv", f > 0), ("review", f == 0)]:
            for s in np.unique(g[b]):
                ix = g == s
                for method, h in [
                    ("LR", data["lr"][i, :, 0] - 1),
                    ("Soft", data["soft"][i].argmax(1)),
                    ("Spare", pred),
                ]:
                    rows.append(
                        dict(
                            split=a,
                            subject=s,
                            scenario=name,
                            model=method,
                            n=int(ix.sum()),
                            flagged=int((flag[ix] > 0).sum()),
                            **classify(y[ix], h[ix]),
                        )
                    )
    save("recovery_windows", preds)
    df = save("recovery_people", rows)
    out = []
    for a, block in df.groupby("split"):
        z = block.pivot(index=["subject", "scenario"], columns="model", values="f1")
        for name, t in [
            ("mean", z.groupby(level="subject").mean()),
            *list(z.groupby(level="scenario")),
        ]:
            out.append(dict(split=a, scenario=name, **t.mean().to_dict(), **paired(t.Spare - t.LR)))
    save("recovery", out)


if __name__ == "__main__":
    main()
