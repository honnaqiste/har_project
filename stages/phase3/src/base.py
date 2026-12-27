# ruff: noqa: E402

"""Group-excluded base predictions. Each set of excluded folds is fitted once."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[k] = "1"
from itertools import combinations
from time import perf_counter
import platform
import sys
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from lightgbm import LGBMClassifier
from prepare import ROOT, DATA, RES, writej, digest
from importlib.metadata import version
import threadpoolctl

FOLDS = (1, 2, 3, 4, 5)
MODELS = ["SVM", "LR", "LGB", "RF", "KNN"]
COMBOS = [c for i in range(1, 6) for c in combinations(range(5), i)]
TRACKS = ["raw3", "uci"]
INP = ROOT / "inputs"
JOBS = max(1, int(os.environ.get("HAR_JOBS", "4")))


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(RES / (name + ".csv"), index=False, float_format="%.12g")
    return df


def scaled_lr():
    return make_pipeline(StandardScaler(), LogisticRegression(C=3.5, solver="lbfgs", max_iter=1000))


def classifiers():
    # Parameters of analysis/common.py @24d1b1c, one thread per parallel fit.
    return [
        make_pipeline(StandardScaler(), SVC(kernel="linear", C=100, random_state=42)),
        scaled_lr(),
        LGBMClassifier(
            objective="multiclass",
            n_estimators=400,
            learning_rate=0.1,
            num_leaves=7,
            min_child_samples=40,
            colsample_bytree=0.6,
            reg_lambda=1,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        ),
        RandomForestClassifier(
            n_estimators=300,
            max_depth=30,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=142,
            max_features="log2",
            n_jobs=1,
        ),
        make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=21, weights="uniform", metric="manhattan", n_jobs=1),
        ),
    ]


def matrix(track):
    folds = pd.read_csv(INP / "subject_folds.csv").set_index("subject")
    meta = pd.concat(
        [pd.read_csv(DATA / f"{track}_{s}.csv") for s in ("train", "test")], ignore_index=True
    )
    meta["fold"] = meta.subject.map(folds.fold).fillna(0).astype(int)
    n = len(pd.read_csv(DATA / f"{track}_train.csv"))
    assert (meta.fold[:n] > 0).all() and (meta.fold[n:] == 0).all()
    if track == "uci":
        assert (meta[:n].groupby("subject").size() == folds.windows.sort_index()).all()
    X = np.vstack([np.load(DATA / f"{track}_{s}.npy") for s in ("train", "test")])
    assert X.shape == (len(meta), 561) and np.isfinite(X).all()
    return X, meta, meta.y.to_numpy() - 1, meta.fold.to_numpy()


def score(model, i, X):
    if i == 0:
        return softmax(model.decision_function(X), axis=1), model.predict(X)
    p = model.booster_.predict(X, num_threads=1) if i == 2 else model.predict_proba(X)
    return p, p.argmax(1)


def predict(models, X):
    q, h = zip(*(score(m, i, X) for i, m in enumerate(models)))
    p = np.stack(q, axis=1)
    assert np.isfinite(p).all() and np.allclose(p.sum(2), 1)
    return p, np.stack(h, axis=1)


def code(ex):
    return "".join(map(str, sorted(ex))) or "0"


def pools():
    for i in range(1, 4):
        yield from combinations(FOLDS, i)
    yield ()


def job(args):
    t = perf_counter()
    track, ex = args
    X, m, y, f = matrix(track)
    tr = (f > 0) & ~np.isin(f, ex)
    va = np.isin(f, ex or (0,))
    assert set(m.subject[tr]).isdisjoint(m.subject[va])
    models = classifiers()
    laps = []
    for model in models:
        b = perf_counter()
        model.fit(X[tr], y[tr])
        laps.append(round(perf_counter() - b, 2))
    p, h = predict(models, X[va])
    np.savez_compressed(DATA / f"{track}_ex{code(ex)}.npz", idx=np.flatnonzero(va), p=p, h=h)
    print(track, code(ex), laps, "total", round(perf_counter() - t, 2), flush=True)
    return dict(
        track=track,
        excluded=code(ex),
        n_train=int(tr.sum()),
        n_eval=int(va.sum()),
        **{
            k: " ".join(map(str, sorted(set(m.subject[s]))))
            for k, s in [("train", tr), ("evaluate", va)]
        },
    )


def runpool(fn, items):
    with ProcessPoolExecutor(max_workers=JOBS, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(fn, items))


def raw_scores(track, f, excluded, inner=False):
    """Scores only for the target sides. Inner OOF excludes the *entire* surrounding holdout."""
    ex = tuple(excluded)
    p = np.full((len(f), 5, 6), np.nan)
    h = np.full((len(f), 5), -1, dtype=int)
    parts = [(ex + (g,), [g]) for g in FOLDS if g not in ex] if inner else [(ex, ex or (0,))]
    for locks, target in parts:
        with np.load(DATA / f"{track}_ex{code(locks)}.npz") as z:
            idx = z["idx"]
            assert np.array_equal(idx, np.flatnonzero(np.isin(f, locks or (0,))))
            take = np.isin(f[idx], target)
            assert np.isnan(p[idx[take]]).all()
            p[idx[take]] = z["p"][take]
            h[idx[take]] = z["h"][take]
    pick = (f > 0) & ~np.isin(f, ex) if inner else np.isin(f, ex or (0,))
    assert np.array_equal(np.isfinite(p).all((1, 2)), pick)
    return p[pick], h[pick], pick


if __name__ == "__main__":
    assert digest(ROOT / "PROTOCOL.md") == (INP / "plan.sha256").read_text().split()[0]
    writej(
        RES / "env.json",
        dict(
            system=platform.platform(),
            python=sys.version,
            versions={
                k: version(k)
                for k in [
                    "numpy",
                    "pandas",
                    "scipy",
                    "scikit-learn",
                    "lightgbm",
                    "matplotlib",
                    "joblib",
                ]
            },
            libraries=[
                {k: v for k, v in info.items() if k != "filepath"}
                for info in threadpoolctl.threadpool_info()
            ],
        ),
    )
    jobs = [(track, ex) for ex in pools() for track in TRACKS]
    save("fits", runpool(job, jobs))
