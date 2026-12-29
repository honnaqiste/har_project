"""Matched TabPFN ablation preserving original marginal columns instead of PCA."""

from pathlib import Path
import os
import hashlib
import time
import json
from pfn import FILE, SHA, TabPFNClassifier, torch
import numpy as np
from core import standard
from data import state, matrix, masks, jobs, savepred


def choose(x, y, g):
    # Each of six classes can nominate eight variables. Suppress redundant nominations.
    means = np.stack([[x[(y == c) & (g == u)].mean(0) for u in np.unique(g)] for c in range(6)])
    mu = means.mean(1)
    delta = mu - (mu.sum(0) - mu) / 5
    score = abs(delta) / np.sqrt(0.3 + means.var(1) + means.var(1).mean(0))
    c = np.nan_to_num(np.corrcoef(x.T))
    ids = []
    for _ in range(8):
        for k in range(6):
            j = np.argmax(score[k])
            ids.append(int(j))
            score *= 1 - 0.94 * np.abs(c[j]) ** 2
            score[:, j] = -1
    assert len(set(ids)) == 48
    return ids


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "sel")
    if dest.exists() and not refresh:
        return
    start = time.perf_counter()
    path = Path(os.environ.get("PFN_DIR", "cache")) / FILE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    z, t = standard(X[tr], X[va])
    ids = choose(z, y[tr], g[tr])
    rng = np.random.default_rng(2305)
    labels = 10 * g[tr] + y[tr]
    ii = np.concatenate(
        [rng.choice(np.where(labels == c)[0], size=10, replace=False) for c in np.unique(labels)]
    )
    rng.shuffle(ii)
    train = z[ii][:, ids].astype("float32")
    test = t[:, ids].astype("float32")
    clf = TabPFNClassifier(
        model_path=path,
        device="cpu",
        n_estimators=2,
        random_state=2305,
        fit_mode="fit_preprocessors",
        n_preprocessing_jobs=1,
        ignore_pretraining_limits=True,
    )
    clf.fit(train, y[tr][ii])
    p = clf.predict_proba(test)
    c = clf.predict_proba(test[[0]])
    diff = float(abs(c - p[[0]]).max())
    print(track, e, "drift", diff, "time", time.perf_counter() - start, flush=True)
    assert diff < 0.001
    dest.with_suffix(".json").write_text(
        json.dumps(
            dict(
                n_context=len(ii),
                n_test=len(test),
                columns=[i + 1 for i in ids],
                n_checks=1,
                max_diff=diff,
            )
        )
    )
    savepred(dest, va, {"PFNSel": p})


if __name__ == "__main__":
    torch.set_num_threads(int(os.getenv("PFN_THREADS", 2)))
    for args in jobs()[1]:
        fit(args)
