"""Independent refits of phase four, including double-exclusion fits for nested selection."""

import numpy as np
from lightgbm import LGBMClassifier
from data import DATA, matrix, masks, run, savepred, state
from core import stable, balance, standard, kernel, geometry, mix, gatefit, weight, combine


def prior(x, y, g, t, rot, pitch, do_flat):
    lgb = LGBMClassifier(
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
    )
    root = lgb.fit(x, y).booster_.predict(t, num_threads=1)
    out = {"LGB": root}
    for task, ix, rep in [
        ("p", y < 3, pitch),
        ("a", y < 3, rot),
        ("s", (y >= 3) & (y < 5), rot),
        ("f", y >= 0, rot),
    ]:
        if task == "f" and not do_flat:
            continue
        z = np.vstack((x[ix], rep[ix]))
        yy = np.tile(y[ix], 2) - (3 if task == "s" else 0)
        gg = np.tile(g[ix], 2)
        w = balance(yy, gg)
        a, b = standard(z, t)
        if task == "a":
            h = stable(a, yy, gg)
            a, b = a * h, b * h
        if task == "f":
            out["FlatAug"] = kernel(a, b, yy, 5, 0.35, w)
        if task in ("s", "f"):
            u, v = standard(geometry(z)[0], geometry(t)[0])
            a, b = mix(a, u), mix(b, v)
        out[task if task != "f" else "FlatAlign"] = kernel(a, b, yy, 5, 0.35, w)
    alpha = weight(t, gatefit(x[y < 3]))
    out["dyn"] = (1 - alpha) * out["p"] + alpha * out["a"]
    out["Final"] = combine(root, out["dyn"], out["s"])
    return out


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "ref")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    i = np.flatnonzero(tr)
    rot, pitch = [np.load(DATA / f"{track}_{k}.npy")[i] for k in ["augment", "pitch"]]
    out = prior(X[i], y[i], g[i], X[va], rot, pitch, len(e) == 1)
    savepred(dest, va, out)
    print(track, e, len(i), va.sum(), flush=True)


if __name__ == "__main__":
    run(fit)
