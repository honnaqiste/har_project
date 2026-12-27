"""All scores computed one window at a time in a training-only feature space."""

import time
import numpy as np
from scipy.special import ndtri, softmax

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier
from data import NODES, run, matrix, masks, savepred, state


def tree(n=6):
    return LGBMClassifier(
        objective="multiclass" if n > 2 else "binary",
        n_estimators=400 if n == 6 else 260,
        learning_rate=0.1,
        num_leaves=7,
        min_child_samples=40,
        colsample_bytree=0.6,
        reg_lambda=1,
        random_state=42,
        n_jobs=1,
        verbosity=-1,
    )


def treepredict(m, x):
    p = m.booster_.predict(x, num_threads=1)
    return np.column_stack((1 - p, p)) if p.ndim == 1 else p


class Rank:
    """Empirical CDF of each column, averaging exact ties before Gaussian transform."""

    def fit(self, x):
        self.sorted = np.sort(x.T, axis=1)
        return self

    def transform(self, x):
        z = np.empty_like(x, dtype=float)
        for j, s in enumerate(self.sorted):
            a = np.ascontiguousarray(x[:, j])
            z[:, j] = (np.searchsorted(s, a, "left") + np.searchsorted(s, a, "right")) / (
                2 * len(s)
            )
        return ndtri(np.clip(z, 0.003, 0.997))


def balance(y, g):
    tag = 10 * g + y
    return len(y) / (np.bincount(tag)[tag] * len(np.unique(tag)))


def stable(x, y, g):
    # A diagonal metric uses both between-class separation and same-class subject drift.
    mu = np.array([[x[(g == u) & (y == c)].mean(0) for c in np.unique(y)] for u in np.unique(g)])
    v = mu.var(0).mean(0)
    b = mu.mean(0).var(0)
    w = (b + 0.014) / (v + 0.06)
    w = np.minimum(w, 10 * w.mean())
    return np.sqrt(w / w.mean())


def sq(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * (a @ b.T)
    return np.maximum(d, 0)


def kernel(x, t, y, c=5, gamma=0.45, weights=None):
    # One-vs-rest margins share the same Gram matrix.
    k = np.exp((-gamma / x.shape[1]) * sq(x, x))
    kt = np.exp((-gamma / x.shape[1]) * sq(t, x))
    n = len(np.unique(y))
    s = np.array(
        [
            SVC(C=c, kernel="precomputed", cache_size=150, tol=0.001)
            .fit(k, y == i, sample_weight=weights)
            .decision_function(kt)
            for i in range(n if n > 2 else 1)
        ]
    ).T
    return softmax(2 * (s if n > 2 else np.column_stack([s, -s])), axis=1)


def branch(x, y, g, t):
    m = tree(len(np.unique(y))).fit(x, y)
    out = {"Tree": treepredict(m, t)}
    out["Extra"] = (
        ExtraTreesClassifier(
            n_estimators=224, max_features="sqrt", min_samples_leaf=2, random_state=42, n_jobs=1
        )
        .fit(x, y)
        .predict_proba(t)
    )
    w = balance(y, g)
    scaler = StandardScaler().fit(x)
    a, b = [np.clip(scaler.transform(v), -5, 5) for v in (x, t)]
    out["Z"] = kernel(a, b, y)
    r = Rank().fit(x)
    a, b = r.transform(x), r.transform(t)
    out["Rank"] = kernel(a, b, y)
    out["Person"] = kernel(a, b, y, weights=w)
    out["LR"] = LogisticRegression(C=0.1, max_iter=1200).fit(a, y, sample_weight=w).predict_proba(b)
    mask = stable(a, y, g)
    out["Stable"] = kernel(a * mask, b * mask, y, weights=w)
    out["Smooth"] = kernel(a * mask, b * mask, y, c=2, gamma=0.12, weights=w)
    return out


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "base")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    start = time.perf_counter()
    out = {"LGB": treepredict(tree().fit(X[tr], y[tr]), X[va])}
    if len(e) == 1:
        r = Rank().fit(X[tr])
        a, b = r.transform(X[tr]), r.transform(X[va])
        out["FlatRBF"] = kernel(a, b, y[tr])
        out["FlatET"] = (
            ExtraTreesClassifier(
                n_estimators=256, max_features="sqrt", min_samples_leaf=1, random_state=42, n_jobs=1
            )
            .fit(X[tr], y[tr])
            .predict_proba(X[va])
        )
        out["FlatPerson"] = treepredict(
            tree().fit(X[tr], y[tr], sample_weight=balance(y[tr], g[tr])), X[va]
        )
    for node, s in NODES.items():
        train = tr & (y >= s.start) & (y < s.stop)
        z = branch(X[train], y[train] - s.start, g[train], X[va])
        out.update({node + k: p for k, p in z.items()})
    savepred(dest, va, out)
    print(track, e, tr.sum(), va.sum(), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    run(fit)
