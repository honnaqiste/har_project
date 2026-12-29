"""Re-fit the final 3 s reference system for inference. Expects a 150 by 6 CSV, without header."""

from base import DATA, RES, classifiers, predict, scaled_lr
from recover import detect
from features import extract
from layers import signals, temp
from prepare import LABELS
import numpy as np
import pandas as pd
import sys
import json


def ensure_inputs(k):
    # From a fresh ZIP, construct the training cache on demand without touching result tables.
    if not all(
        (DATA / name).is_file()
        for name in ["raw3_train.csv", "raw3_train.npy", "windows_train.npy"]
    ):
        import prepare
        from contextlib import redirect_stdout

        prepare.RES = DATA / "preparation"
        with redirect_stdout(sys.stderr):
            prepare.download()
            prepare.raw(prepare.official())
    if k > 0:
        from stress_inputs import job, scenarios
        from contextlib import redirect_stdout

        item = [s for s in scenarios() if s[1] == "lost"][k - 1]
        if not (DATA / f"z_{item[0]}.npy").exists():
            with redirect_stdout(sys.stderr):
                job(item)


def infer(w):
    if w.shape != (150, 6) or not np.isfinite(w).all():
        raise ValueError("Expected 150 rows and six finite channels")
    k = int(detect(w[None])[0])
    if k < 0:
        return dict(decision="暂缓", reason="多轴全零")
    ensure_inputs(k)
    X = extract(w[None])[0]
    y = pd.read_csv(DATA / "raw3_train.csv").y.to_numpy() - 1
    if k > 0:
        tag = "lost_" + ["accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ"][k - 1]
        z = np.load(DATA / f"z_{tag}.npy", mmap_mode="r")[: len(y)]
        h = scaled_lr().fit(z, y).predict(X)[0]
        return dict(
            route=tag, decision=LABELS[h], confidence=None, reason="触发备用模型，概率未单独校准"
        )
    train = np.load(DATA / "raw3_train.npy")
    p, h = predict([m.fit(train, y) for m in classifiers()], X)
    t = pd.read_csv(RES / "parameters.csv").query('track=="raw3" and fold==0').temperature.iloc[0]
    lim = (
        pd.read_csv(RES / "thresholds.csv")
        .query('track=="raw3" and fold==0 and method=="Gap" and target==90')
        .c1.iloc[0]
    )
    q = temp(p.mean(1), t)[0]
    gap = signals(p, h)["Gap"][0]
    return dict(
        route="Soft",
        answer=LABELS[q.argmax()],
        decision=LABELS[q.argmax()] if gap <= lim else "暂缓",
        probabilities=dict(zip(LABELS, q.tolist())),
        votes=[LABELS[i] for i in h[0]],
        risk=float(gap),
        cut=float(lim),
    )


if __name__ == "__main__":
    print(json.dumps(infer(np.loadtxt(sys.argv[1], delimiter=",")), indent=2, ensure_ascii=False))
