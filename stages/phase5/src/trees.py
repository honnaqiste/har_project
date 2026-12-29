"""Matched gradient boosting controls. No validation set, early stopping or test feedback."""

from time import perf_counter
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
import numpy as np
from data import DATA, matrix, masks, savepred, state, run
from core import balance


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "trees")
    if dest.exists() and not refresh:
        return
    X, meta, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    i = np.flatnonzero(tr)
    out = {}
    for aug in [False, True]:
        x = X[i]
        if aug:
            x = np.vstack((x, np.load(DATA / f"{track}_augment.npy")[i]))
        yy, gg = np.tile(y[i], 1 + int(aug)), np.tile(g[i], 1 + int(aug))
        w = balance(yy, gg)
        for k, model in [
            (
                "Cat",
                CatBoostClassifier(
                    depth=6,
                    iterations=360,
                    learning_rate=0.115,
                    rsm=0.33,
                    l2_leaf_reg=3,
                    border_count=64,
                    random_seed=2305,
                    verbose=False,
                    loss_function="MultiClass",
                    thread_count=1,
                    allow_writing_files=False,
                ),
            ),
            (
                "XGB",
                XGBClassifier(
                    n_estimators=270,
                    learning_rate=0.12,
                    max_depth=4,
                    subsample=0.86,
                    colsample_bytree=0.4,
                    max_bin=96,
                    reg_lambda=2,
                    min_child_weight=3,
                    objective="multi:softprob",
                    tree_method="hist",
                    random_state=2305,
                    n_jobs=1,
                ),
            ),
        ]:
            start = perf_counter()
            model.fit(x, yy, sample_weight=w)
            out[k + ("Rot" if aug else "")] = model.predict_proba(X[va])
            print(track, e, k, aug, round(perf_counter() - start, 2), flush=True)
    savepred(dest, va, out)


if __name__ == "__main__":
    run(fit)
