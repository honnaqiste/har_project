"""Refit and export the exploratory fixed model. No pickle or target-set normalization."""

from pathlib import Path
import argparse
import numpy as np
from sklearn.svm import SVC
from scipy.special import softmax
import lightgbm as lgb
from prepare import ROOT, DATA, extract, LABELS
from models import Rank, stable, balance, sq, tree
from data import matrix
from geometry import geometry
from flat import mix
from advance import gatefit, weight
from selectors_har import combine


def design(x, prefix, params, training=False, y=None, g=None):
    def rank(x, key):
        r = Rank()
        if training:
            params[key] = r.fit(x).sorted
        r.sorted = params[key]
        return r.transform(x)

    a = rank(x, prefix + "rank")
    if prefix == "s":
        return mix(a, rank(geometry(x)[0], prefix + "inv"))
    if prefix == "a":
        if training:
            params["metric"] = stable(a, y, g)
        a = a * params["metric"]
    return a


def fit_model(track, hold=None):
    X, m, y, g, f = matrix(track)
    tr = np.ones(len(y), dtype=bool) if hold is None else ~np.isin(g, np.atleast_1d(hold))
    rot = np.load(DATA / f"{track}_augment.npy")
    variants = np.load(DATA / f"{track}_style.npz")
    params = {"gate": np.array(gatefit(X[tr & (y < 3)]))}
    booster = tree().fit(X[tr], y[tr]).booster_
    for prefix, replica in [("p", variants["pitch"]), ("a", rot), ("s", rot)]:
        idx = tr & (((y >= 3) & (y < 5)) if prefix == "s" else (y < 3))
        yy = np.tile(y[idx], 2) - (3 if prefix == "s" else 0)
        gg = np.tile(g[idx], 2)
        train = np.vstack([X[idx], replica[idx]])
        a = design(train, prefix, params, True, yy, gg)
        k = np.exp(-0.35 / a.shape[1] * sq(a, a))
        coeff = []
        for c in range(1 if prefix == "s" else 3):
            model = SVC(C=5, kernel="precomputed", cache_size=150, tol=0.001).fit(
                k, yy == c, sample_weight=balance(yy, gg)
            )
            dual = np.zeros(len(a) + 1)
            dual[model.support_] = model.dual_coef_[0]
            dual[-1] = model.intercept_[0]
            coeff.append(dual)
        del k
        coeff = np.stack(coeff, axis=1)
        use = (coeff[:-1] != 0).any(1)
        params[prefix + "coef"] = coeff[:-1][use]
        params[prefix + "bias"] = coeff[-1]
        params[prefix + "train"] = a[use]
    return booster, params


def predict(model, x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 561 or not len(x) or not np.isfinite(x).all():
        raise ValueError("需要非空且有限的 N × 561 统计量矩阵")
    booster, params = model
    p = booster.predict(x, num_threads=1)

    def expert(tag):
        t = design(x, tag, params)
        k = np.exp(-0.35 / t.shape[1] * sq(t, params[tag + "train"]))
        margin = k @ params[tag + "coef"] + params[tag + "bias"]
        if tag == "s":
            margin = np.hstack([margin, -margin])
        return softmax(2 * margin, axis=1)

    j, center, lo, hi = params["gate"]
    w = weight(x, (int(j), center, lo, hi))
    v = combine(p, (1 - w) * expert("p") + w * expert("a"), expert("s"))
    return p, v


def export(track):
    path = ROOT / "models" / track
    path.mkdir(exist_ok=True, parents=True)
    booster, params = fit_model(track)
    booster.save_model(str(path / "root.txt"))
    np.savez_compressed(path / "kernels.npz", **params)


def load_model(track):
    p = ROOT / "models" / track
    with np.load(p / "kernels.npz", allow_pickle=False) as a:
        return lgb.Booster(model_file=str(p / "root.txt")), dict(a)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", default="raw3", choices=["raw3", "bridge"])
    p = parser.add_mutually_exclusive_group(required=True)
    p.add_argument("--export", action="store_true")
    p.add_argument("--window", type=Path)
    p.add_argument("--features", type=Path)
    args = parser.parse_args()
    if args.export:
        return export(args.track)
    if args.window:
        raw = np.loadtxt(args.window, delimiter=",")
        x = extract(raw[None])[0]
    else:
        x = np.loadtxt(args.features, delimiter=",", ndmin=2)
    _, scores = predict(load_model(args.track), x)
    for row in scores:
        i = row.argmax()
        print(i + 1, LABELS[i], np.round(row, 5).tolist())


if __name__ == "__main__":
    main()
