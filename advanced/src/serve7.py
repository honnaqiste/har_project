"""Single-window inference. No dataset, previous windows or subject fields at predict time."""

import argparse
import json
from pathlib import Path
import numpy as np
from prepare import ROOT, LABELS
from paths import pack, unpack, SPARE, gait
from micro import signal, div, restore, encode
from probes import quiet, mag
from delta import delta
from spectrum import transform
from station import base_dist, margins
from fit7 import dynamic_predict
from system6 import substitute

NAMES = [
    "av.mean.step1",
    "ah.mean.step1",
    "gv.mean.step1",
    "gh.mean.step1",
    "gv.by.gh.step1",
    "calm1",
    "calm5",
    "gait.gv.lag",
    "gait.gv.corr",
    "gait.gv.harmonic",
    "gait.gv.gh.phase",
]


def extra(w):
    _, av, ah, v, h = signal(w)
    a = [div(mag(np.diff(z, axis=1)).mean(1), mag(z).mean(1)) for z in [av, ah, v, h]]

    def relative(k):
        return div(
            div(quiet(v[:, k:] - v[:, :-k]), quiet(h[:, k:] - h[:, :-k])), div(quiet(v), quiet(h))
        )

    b = v[:, :, 0]
    return np.column_stack(
        [*a, div(a[2], a[3]), relative(1), relative(5), gait(b - b.mean(1, keepdims=True), mag(h))]
    )


def vector(w):
    w = np.asarray(w, dtype="d")
    if w.ndim == 2:
        w = w[None]
    if w.ndim != 3 or w.shape[1:] != (150, 6) or not len(w) or not np.isfinite(w).all():
        raise ValueError("需要 150 × 6 的有限数值，支持带批次维度的数组")
    q = encode(transform(w), w, delta)[0]
    out = pack(q, extra(w))
    if not np.isfinite(out).all():
        raise ValueError("无效窗口")
    return out


class Predictor:
    def __init__(self, track, folder=ROOT / "models"):
        if track not in ["raw3", "bridge"]:
            raise ValueError("unknown track")

        def read(k):
            f = Path(folder) / f"{track}_{k}.npz"
            with np.load(f, allow_pickle=False) as z:
                return dict(z)

        self.gait = read("gait")
        self.still = read("static")

    def scores(self, x):
        x = np.asarray(x, dtype="d")
        v = unpack(x)
        s = restore(v)
        a = x[:, SPARE]
        p = dynamic_predict(s, a[:, 7:], self.gait)
        m = margins(base_dist(v, s, self.still), a[:, :7], self.still, ["Far"])["Far"]
        z = substitute(p, m)
        if not np.isfinite(z).all() or not np.allclose(z.sum(1), 1):
            raise ValueError("invalid model output")
        return z

    def predict(self, x):
        return self.scores(x).argmax(1) + 1


def main():
    p = argparse.ArgumentParser(description="Flex_Far, UCI HAR23. 无表头 CSV 或 NPY")
    p.add_argument("track", choices=["raw3", "bridge"])
    z = p.add_mutually_exclusive_group(required=True)
    z.add_argument("--window", type=Path)
    z.add_argument("--vector", type=Path)
    p.add_argument("--models", type=Path, default=ROOT / "models")
    a = p.parse_args()
    f = a.window or a.vector
    u = (
        np.load(f, allow_pickle=False)
        if f.suffix == ".npy"
        else np.loadtxt(f, delimiter=",", ndmin=2)
    )
    x = vector(u) if a.window else np.atleast_2d(u)
    result = Predictor(a.track, a.models)
    for i in range(0, len(x), 128):
        for z in result.scores(x[i : i + 128]):
            k = int(z.argmax())
            print(
                json.dumps(
                    dict(label=k + 1, name=LABELS[k], decision_scores=z.round(6).tolist()),
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
