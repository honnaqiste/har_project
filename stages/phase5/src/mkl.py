"""Multiple kernel SVM. Kernel alignment is fit from training people and labels only."""

from time import perf_counter
import numpy as np
from scipy.optimize import nnls
from scipy.special import softmax
from sklearn.svm import SVC
from data import DATA, matrix, masks, run, state, savepred
from core import geometry, standard, sq, balance

NAMES = [
    "Body",
    "Gravity",
    "Jerk",
    "Gyro",
    "GyroJerk",
    "Magnitude",
    "FFTAcc",
    "FFTJerk",
    "FFTGyro",
    "FFTMag",
    "Angles",
    "Projection",
]
EDGES = [0, 40, 80, 120, 160, 200, 265, 344, 423, 502, 554, 561]


def views(x, t):
    a, b = standard(x, t)
    inv = standard(geometry(x)[0], geometry(t)[0])
    return [
        (np.ascontiguousarray(a[:, i:j]), np.ascontiguousarray(b[:, i:j]))
        for i, j in zip(EDGES, EDGES[1:])
    ] + [inv]


def splitdraw(y, g):
    # Every subject x class contributes exactly 20 draws, independent of its duration.
    r = np.random.default_rng(2305)
    tag = g * 10 + y
    cells = [np.where(tag == k)[0] for k in np.unique(tag)]
    idx = np.concatenate([r.choice(a, 20, replace=len(a) < 20) for a in cells])
    return idx


def rbf(x, t):
    return np.exp(-0.35 * (sq(x, t) / x.shape[1]))


def weights(v, y, g):
    idx = splitdraw(y, g)
    i, j = np.triu_indices(len(idx), 1)
    i, j = idx[i], idx[j]
    t = np.where(y[i] == y[j], 1.0, -1.0)
    x = np.column_stack([rbf(a[idx], a[idx])[np.triu_indices(len(idx), 1)] for a, b in v])
    n = x.shape[1]
    result = {"Equal": np.ones(n) / n}
    for k, m in [("AllPairs", i != j), ("Cross", g[i] != g[j])]:
        # Nonnegative, regularized least squares on centered pair similarities.
        A = x[m] - x[m].mean(0)
        B = t[m] - t[m].mean()
        H = A.T @ A
        # low-dimensional NNLS with same Gram matrix as augmented regression
        R = np.linalg.cholesky(H + np.eye(n) * (0.08 * np.trace(H) / n)).T
        coef = nnls(R, np.linalg.solve(R.T, A.T @ B))[0]
        coef = coef / coef.sum() if coef.sum() > 1e-10 else result["Equal"].copy()
        result[k] = 0.75 * coef + 0.25 / n
        if k == "Cross":
            result["Sparse"] = coef
            result["BestGroup"] = np.eye(n)[np.argmax(coef)]
    return result


def predict_gram(K, Q, y, g, c=5):
    w = balance(y, g)
    n = len(np.unique(y))
    K = np.asarray(K, dtype="float64", order="C")
    s = []
    for j in range(n if n > 2 else 1):
        model = SVC(C=c, kernel="precomputed", tol=0.001, cache_size=80).fit(
            K, y == j, sample_weight=w
        )
        s.append(Q[:, model.support_] @ model.dual_coef_[0] + model.intercept_[0])
    if n == 2:
        s += [-s[0]]
    return softmax(2 * np.stack(s, axis=1), axis=1)


def mkl(x, t, y, g, full=False):
    vs = views(x, t)
    w = weights(vs, y, g)
    if not full:
        w = {k: w[k] for k in ("Cross", "Equal")}
    # Accumulate an explicit nonnegative sum of component Gram matrices.
    # Compute only one view at a time. Float32 storage, float64 libsvm.
    both = len(x) + len(t)
    gram = {k: np.zeros((both, len(x)), dtype="f") for k in w}
    for j, (a, b) in enumerate(vs):
        for lo in range(0, both, 640):
            sub = slice(lo, lo + 640)
            M = rbf(np.vstack((a, b))[sub], a).astype("f")
            for key, coef in w.items():
                if coef[j] > 0:
                    gram[key][sub] += np.float32(coef[j]) * M
    probs = {}
    for name in w:
        z = gram.pop(name)
        probs[name] = predict_gram(z[: len(x)], z[len(x) :], y, g)
    return probs, w


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "multi")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    rot = np.load(DATA / f"{track}_augment.npy")
    out = {}
    info = {}
    st = perf_counter()
    for node, ab, groups in [("s", 3, (y >= 3) & (y < 5)), ("d", 0, y < 3)]:
        use = np.flatnonzero(tr & groups)
        z = X[use]
        for aug in [True, False] if node == "s" else [True]:
            r = 2 if aug else 1
            p, w = mkl(
                np.vstack((z, rot[use])) if aug else z,
                X[va],
                np.tile(y[use] - ab, r),
                np.tile(g[use], r),
                full=node == "s" and aug,
            )
            prefix = node + ("" if aug else "Clean")
            info.update({prefix + k: v for k, v in w.items()})
            out.update({prefix + k: v for k, v in p.items()})
    np.savez_compressed(state(track, e, "coef"), **info)
    savepred(dest, va, out)
    print(track, e, round(perf_counter() - st, 2), flush=True)


if __name__ == "__main__":
    run(fit)
