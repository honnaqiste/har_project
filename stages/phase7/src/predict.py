"""Train and use either fixed 561-column classifier. Plain NPZ arrays, no pickle or external services."""

from pathlib import Path
import argparse
import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from data import matrix, DATA
from prepare import ROOT, LABELS, extract
from coupling import moments
from spectrum import transform, recover, SLOTS
from alternate import LEFT, modified, posture
from core import Rank, sq, combine, balance, geometry, stable, gatefit, weight


def parts(v, key, params, y=None, g=None):
    def normal(z, j):
        r = Rank()
        label = key + str(j)
        if y is not None:
            params[label] = r.fit(z).sorted
        r.sorted = params[label]
        return r.transform(z).astype("f")

    if key == "r":
        return [(1.0, normal(v[:, LEFT], 0))]
    original = bool(params["original"])
    x = v if original else recover(v)
    b = normal(x, 0)
    if key == "a":
        if y is not None:
            r = Rank()
            r.sorted = params[key + "0"]
            params["stable"] = stable(r.transform(x), y, g)
        r = Rank()
        r.sorted = params[key + "0"]
        b = (r.transform(x) * params["stable"]).astype("f")
    if original:
        if key == "l":
            return [(0.4, b), (0.6, normal(geometry(x)[0], 1))]
        more = moments(x)
        if key == "s":
            return [
                (0.28, b),
                (0.42, normal(geometry(x)[0], 1)),
                (0.15, normal(more["VH"], 2)),
                (0.15, normal(more["Rate"], 3)),
            ]
        return [(0.5, b), (0.5, normal(more["Spin" if key == "a" else "VH"], 2))]
    z = normal(v[:, SLOTS], 2)
    if key == "s":
        return [(0.26, b), (0.39, normal(geometry(x)[0], 1)), (0.35, z)]
    return [(0.65, b), (0.35, z)]


def gram(a, b, gamma):
    def d(j):
        p = a[j][1]
        return sq(p, b[j]) / p.shape[1]

    if gamma == 0.55:
        dist = np.sqrt(0.4 * d(0) + 0.6 * d(1))
    elif len(a) == 4:
        dist = 0.7 * (0.4 * d(0) + 0.6 * d(1)) + 0.15 * d(2) + 0.15 * d(3)
    elif len(a) == 3:
        dist = 0.65 * (0.4 * d(0) + 0.6 * d(1)) + 0.35 * d(2)
    else:
        dist = sum(w * d(j) for j, (w, _) in enumerate(a))
    return np.asarray(np.exp(-gamma * dist), dtype=float, order="C")


def param(key, original):
    if key == "l":
        return 10, 0.55
    if key == "s":
        return (1.5 if original else 1), 0.1
    return 5, 0.35


def fit_bank(v, y, g, rot, pitch, original=False):
    assert len(v) == len(rot) == len(pitch) and v.shape[1] == 561
    par = {"original": original, "gate": np.array(gatefit(v[y < 3]))}
    for key, rep in [("r", None), ("p", pitch), ("a", rot), ("s", rot)] + (
        [("l", rot)] if original else []
    ):
        if key == "r":
            z, yy, gg = v, (y < 3).astype(int), g
            w = balance(y, g)
        else:
            i = (y >= 3) & (y < 5) if key in ("s", "l") else y < 3
            z = np.vstack((v[i], rep[i] if original else modified(v[i], rep[i])))
            yy = np.tile(y[i] - (3 if key in ("s", "l") else 0), 2)
            gg = np.tile(g[i], 2)
            w = balance(yy, gg)
        views = parts(z, key, par, yy, gg)
        coeff = []
        if key == "r":
            rank = Rank()
            rank.sorted = par["r0"]
            c = rank.transform(z[:, LEFT])
            model = SVC(C=5, gamma=0.35 / c.shape[1]).fit(c, yy, sample_weight=w)
            par["rX0"] = c[model.support_]
            par["rcoef"] = model.dual_coef_.T
            par["rbias"] = model.intercept_
            continue
        gram0 = gram(views, [b for _, b in views], param(key, original)[1])
        for h in range(1 if key in ("s", "l") else 3):
            mod = SVC(
                kernel="precomputed", C=param(key, original)[0], tol=0.001, cache_size=90
            ).fit(gram0, yy == h, sample_weight=w)
            coef = np.zeros(len(z) + 1)
            coef[mod.support_] = mod.dual_coef_[0]
            coef[-1] = mod.intercept_[0]
            coeff.append(coef)
        del gram0
        c = np.stack(coeff, axis=1)
        i = (c[:-1] != 0).any(1)
        par[key + "coef"] = c[:-1][i]
        par[key + "bias"] = c[-1]
        for j, (_, u) in enumerate(views):
            par[key + "X" + str(j)] = u[i]
    return par


def predict(par, v):
    v = np.asarray(v, dtype=float)
    if v.ndim != 2 or v.shape[1] != 561 or not len(v) or not np.isfinite(v).all():
        raise ValueError("需要非空、有限的 N × 561 特征")

    def expert(key):
        if key == "r":
            rank = Rank()
            rank.sorted = par["r0"]
            c = rank.transform(v[:, LEFT])
            K = np.exp(-0.35 / c.shape[1] * sq(c, par["rX0"]))
        else:
            a = parts(v, key, par)
            K = gram(
                a,
                [par[key + "X" + str(j)] for j in range(len(a))],
                param(key, bool(par["original"]))[1],
            )
        margin = K @ par[key + "coef"] + par[key + "bias"]
        if key == "r":
            return (margin[:, 0] > 0).astype(float)
        if key in ("s", "l"):
            margin = np.column_stack((margin, -margin))
        return softmax(2 * margin, axis=1)

    j, center, lo, hi = par["gate"]
    w = weight(v, (int(j), center, lo, hi))
    stats = (expert("s") + expert("l")) / 2 if bool(par["original"]) else expert("s")
    return combine(posture(v, expert("r")), expert("p") * (1 - w) + w * expert("a"), stats)


def arrays(track, original=False):
    v = np.load(DATA / (f"{track}_train.npy" if original else f"{track}_train_spec.npy"))
    _, m, y, g, f = matrix(track)
    r, p = [np.load(DATA / f"{track}_{k}.npy") for k in ["augment", "pitch"]]
    return v, y, g, f, r, p


def export(track, original=False):
    v, y, g, f, r, p = arrays(track, original)
    a = fit_bank(v, y, g, r, p, original)
    path = ROOT / "models"
    path.mkdir(exist_ok=True)
    np.savez_compressed(path / (track + ("_fixed" if original else "_spectrum") + ".npz"), **a)


def load_model(track, original=False):
    with np.load(
        ROOT / "models" / (track + ("_fixed" if original else "_spectrum") + ".npz"),
        allow_pickle=False,
    ) as z:
        return dict(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", choices=["raw3", "bridge"], default="raw3")
    parser.add_argument(
        "--original", action="store_true", help="use the unchanged phase-four columns"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--export", action="store_true")
    group.add_argument("--window", type=Path)
    group.add_argument("--features", type=Path)
    a = parser.parse_args()
    if a.export:
        export(a.track, a.original)
    else:
        v = (
            (lambda z: extract(z)[0] if a.original else transform(z))(
                np.loadtxt(a.window, delimiter=",")[None]
            )
            if a.window
            else np.loadtxt(a.features, delimiter=",", ndmin=2)
        )
        for row in predict(load_model(a.track, a.original), v):
            i = row.argmax()
            print(i + 1, LABELS[i], row.round(6).tolist())
