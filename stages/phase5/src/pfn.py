"""Frozen TabPFN-2.5, local inference. Never fit a transform on query rows."""

import os

os.environ["TABPFN_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
from pathlib import Path
import hashlib
import time
import json
import numpy as np
from data import matrix, masks, savepred, state, jobs
from core import standard
from sklearn.decomposition import PCA
import torch
from tabpfn import TabPFNClassifier

SHA = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"
FILE = "tabpfn-v2.5-classifier-v2.5_default.ckpt"


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "pfn")
    if dest.exists() and not refresh:
        return
    start = time.perf_counter()
    path = Path(os.environ.get("PFN_DIR", "cache")) / FILE
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    z, t = standard(X[tr], X[va])
    pca = PCA(48, random_state=2305, svd_solver="randomized", whiten=True).fit(z)
    rng = np.random.default_rng(2305)
    labels = 10 * g[tr] + y[tr]
    ii = np.concatenate(
        [rng.choice(np.where(labels == c)[0], size=10, replace=False) for c in np.unique(labels)]
    )
    rng.shuffle(ii)
    train = pca.transform(z[ii]).astype("float32")
    test = pca.transform(t).astype("float32")
    clf = TabPFNClassifier(
        model_path=path,
        device=os.getenv("PFN_DEVICE", "cpu"),
        n_estimators=2,
        auto_scale_n_estimators=False,
        random_state=2305,
        fit_mode="fit_preprocessors",
        n_preprocessing_jobs=1,
        ignore_pretraining_limits=True,
    )
    clf.fit(train, y[tr][ii])
    print(track, e, "fit", train.shape, time.perf_counter() - start, flush=True)
    p = clf.predict_proba(test)
    print(track, e, "pred", p.shape, time.perf_counter() - start, flush=True)
    check = np.arange(0, len(test), max(1, len(test) // 17))[::-1].copy()
    b = clf.predict_proba(test[check])
    c = clf.predict_proba(test[[0]])
    diff = float(max(abs(b - p[check]).max(), abs(c - p[[0]]).max()))
    print(track, e, "drift", diff, "time", time.perf_counter() - start, flush=True)
    assert diff < 0.001
    dest.with_suffix(".json").write_text(
        json.dumps(
            dict(
                n_context=len(ii),
                n_test=len(test),
                n_checks=len(check) + 1,
                max_diff=diff,
                pca_variance=float(pca.explained_variance_ratio_.sum()),
            )
        )
    )
    savepred(dest, va, {"PFN48": p})


if __name__ == "__main__":
    torch.set_num_threads(int(os.getenv("PFN_THREADS", 3)))
    for args in jobs()[1]:
        fit(args)
