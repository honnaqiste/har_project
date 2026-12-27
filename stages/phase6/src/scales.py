"""Post-hoc lag sensitivity with a fixed column budget, no record context."""

from time import perf_counter
import sys
import numpy as np
from data import run, state, DATA
from micro import raw, signal, div, rms
from system6 import Context, base, svm, dist, write
from core import balance
from domain import inner_margins

LAGS = {
    "Short": (1, 2, 5),
    "Fast": (1, 3, 9),
    "Prime": (2, 5, 13),
    "Base": (1, 5, 15),
    "Long": (1, 10, 30),
    "Sparse": (2, 10, 40),
    "Slow": (5, 15, 30),
    "Stride": (3, 9, 27),
    "Deep": (1, 13, 48),
    "Paired": (1, 4, 12),
    "Mid": (1, 8, 24),
}
FIELDS = {
    "Std": (0, 1, 2),
    "Low": (3, 1, 2),
    "Upper": (4, 1, 2),
    "Mad": (5, 1, 2),
    "Robust": (0, 6, 7),
    "Tail": (0, 8, 9),
    "Shape": (1, 2, 10),
    "Power": (0, 5, 11),
    "Pulse": (1, 8, 10),
    "Full": (0, 1, 2, 10),
}


def levels(w):
    u, *zs = signal(w)
    h = {}
    for k in sorted({i for s in LAGS.values() for i in s}):
        parts = []
        for z in zs:
            x = z[:, k:] - z[:, :-k]
            n = np.linalg.norm(x, axis=2)
            p, q, m, hq, r = np.quantile(n, [0.1, 0.25, 0.5, 0.75, 0.9], axis=1)
            a = rms(x)
            level = rms(z)
            c = np.median(np.linalg.norm(z, axis=2), axis=1)
            parts.append(
                np.column_stack(
                    [
                        q,
                        div(m, a),
                        div(n.mean(1), level),
                        p,
                        r,
                        m,
                        div(p, r),
                        div(m, c),
                        div(hq - q, m),
                        div(r, level),
                        div(n.mean(1), a),
                        a,
                    ]
                )
            )
        h[k] = np.stack(parts, axis=1)
    return h


def bank(t, split):
    w = raw(t, split)
    # Each candidate can be computed separately. This bank is only a speed-up.
    parts = [levels(w[i : i + 256]) for i in range(0, len(w), 256)]
    np.savez(
        DATA / f"{t}_{split}_lags.npz",
        **{str(k): np.vstack([p[k] for p in parts]) for k in parts[0]},
    )
    print(t, split, len(w), flush=True)


def block(data, lag, stat):
    return np.concatenate([data[str(k)][:, :, FIELDS[stat]] for k in LAGS[lag]], axis=1).reshape(
        len(data["1"]), -1
    )


def test(args):
    t, e, refresh = args
    path = state(t, e, "scale")
    if path.exists() and not refresh:
        return
    start = perf_counter()
    c = Context(t, e, "Q")
    y, g = c.labels()
    D = base(c)
    out = {}
    m, _ = inner_margins(c)
    w = balance(y, g) * (1 + np.tile((m[:, 2] * (1 - 2 * c.Y)) < 0, 2))
    with np.load(DATA / f"{t}_train_lags.npz") as h:
        a = dict(h)
    for lag, stat in [(s, "Std") for s in LAGS] + [("Base", s) for s in FIELDS if s != "Std"]:
        b = block(a, lag, stat)
        j = np.arange(b.shape[1]) % (4 * len(FIELDS[stat])) >= 2 * len(FIELDS[stat])
        d = 0.7 * D + 0.15 * dist(*c.split(b)) + 0.15 * dist(*c.split(b[:, j]))
        out[lag + stat] = svm(d, y, g, 5, 0.05, w=w / w.mean())
        out[lag + stat + "Equal"] = svm(d, y, g, 5, 0.05)
    write(c, "scale", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    if sys.argv[1] in ["train", "test"]:
        for t in ["raw3", "bridge"]:
            bank(t, sys.argv[1])
    else:
        run(test)
