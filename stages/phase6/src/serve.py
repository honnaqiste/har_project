"""Portable full-training inference, without any test set, session, subject or calibration file."""

import numpy as np
from sklearn.svm import SVC
import argparse
from pathlib import Path
from predict import predict, export, load_model
from prepare import ROOT, LABELS
from micro import PLACE, transform, restore
from delta import delta
from resample import train_data, features
from system6 import Context, substitute
from core import balance, Rank, sq
from tune import PROFILES
from repeat import training_flags, FOUR

SPECS = {
    "base": ["SplitHard", "QuietHard", "QuietSoft"],
    "hybrid": ["HybridSplitHard", "HybridQuietSoft"],
    "tilt": ["TiltSplitSharp"],
}


def distance(a, b):
    return sq(a, b) / a.shape[1]


def recipe(name):
    return PROFILES["Split" if "Split" in name else "Quiet"], (0.25 if "Sharp" in name else 0.05)


def components(track, name):
    if name == "Quartet":
        return FOUR
    if name == "Compact":
        return ["HybridQuietSoft"] if track == "raw3" else ["QuietSoft"]
    if name == "Nested":
        return FOUR if track == "raw3" else ["TiltSplitSharp"]
    return [name]


def encode(w):
    return transform(w, delta)


def train(track):
    (ROOT / "models").mkdir(exist_ok=True)
    export(track)
    ctx = Context(track, "all", "Q")
    bad = training_flags(ctx)
    params = {}
    for mode, names in SPECS.items():
        if mode == "tilt" and track == "raw3":
            continue
        a, b, y, g, h = train_data(ctx, mode, bad)
        mats = features(a, b)[:6]
        buffers = [np.zeros((len(y), len(y)), dtype="f") for _ in range(2)]
        vectors = []
        for i, v in enumerate(mats):
            r = Rank().fit(v)
            params[mode + "rank" + str(i)] = r.sorted
            x = r.transform(v).astype("f")
            vectors.append(x)
            d = distance(x, x)
            for D, prof in zip(buffers, ["Split", "Quiet"]):
                D += d * PROFILES[prof][i]
            del d
        active = np.zeros(len(y), bool)
        coefs = {}
        for name in names:
            D = buffers[int("Quiet" in name)]
            _, gamma = recipe(name)
            w = balance(y, g)
            if "Hard" in name:
                w = w * (1 + h)
                w = w / w.mean()
            clf = SVC(C=3 if "Sharp" in name else 5, kernel="precomputed").fit(
                np.exp(-gamma * D).astype(float), y == 0, sample_weight=w
            )
            active[clf.support_] = True
            coef = np.zeros(len(y))
            coef[clf.support_] = clf.dual_coef_[0]
            params[name + "bias"] = clf.intercept_[0]
            coefs[name] = coef
        for k, value in coefs.items():
            params[k + "c"] = value[active]
        for j, x in enumerate(vectors):
            params[mode + "sv" + str(j)] = x[active]
        print(track, mode, len(y), active.sum(), flush=True)
        del buffers, D
    np.savez_compressed(ROOT / "models" / f"{track}_micro.npz", **params)


class Classifier:
    def __init__(self, t):
        self.t = t
        self.p = load_model(t)
        with np.load(ROOT / "models" / f"{t}_micro.npz", allow_pickle=False) as z:
            self.z = dict(z)

    def scores(self, v, names=("Quartet",)):
        x = restore(v)
        p = predict(self.p, x)
        views = features(x, v[:, PLACE])[:6]
        need = {key for name in names for key in components(self.t, name)}
        out = {}
        for mode, keys in SPECS.items():
            tasks = [key for key in keys if key in need]
            if not tasks:
                continue
            buf = {k: 0 for k in tasks}
            for j, col in enumerate(views):
                r = Rank()
                r.sorted = self.z[mode + "rank" + str(j)]
                d = distance(r.transform(col).astype("f"), self.z[mode + "sv" + str(j)])
                for key in tasks:
                    buf[key] = buf[key] + recipe(key)[0][j] * d
            for k in tasks:
                out[k] = np.exp(-recipe(k)[1] * buf[k]) @ self.z[k + "c"] + self.z[k + "bias"]
        return {
            name: substitute(p, np.mean([out[k] for k in components(self.t, name)], axis=0))
            for name in names
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=["raw3", "bridge"], default="raw3")
    p.add_argument("--model", choices=["Quartet", "Compact", "Nested", *FOUR], default="Quartet")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", action="store_true")
    mode.add_argument("--window", type=Path)
    mode.add_argument("--features", type=Path)
    a = p.parse_args()
    if a.export:
        train(a.track)
    else:
        v = (
            encode(np.loadtxt(a.window, delimiter=",", ndmin=2)[None])
            if a.window
            else np.loadtxt(a.features, delimiter=",", ndmin=2)
        )
        model = Classifier(a.track)
        for start in range(0, len(v), 128):
            for q in model.scores(v[start : start + 128], [a.model])[a.model]:
                i = int(q.argmax())
                print(i + 1, LABELS[i], q.round(6).tolist())
