"""Exploratory rule, its grid, and an inner-selection control. No review labels in decisions."""

import itertools
import json
import sys
import numpy as np
from data import NODES, FOLDS, matrix, state, masks, savepred
from selectors_har import BASIC, parts, read, combine, freeze, assemble
from prepare import RES

KINDS = ("base", "metric", "phys", "rot", "fine")
EXT = KINDS + ("gate",)
GRID = {
    f"G{axis}{int(100 * q)}{side}": (col, q, *pair)
    for axis, col in [("X", 40), ("Z", 42)]
    for q in (0.5, 0.8, 0.9, 0.95)
    for side, pair in enumerate([("Pitch", "AugStable"), ("Stable", "Focus")])
}
MEAN = {
    "MixPA": ("Pitch", "AugStable"),
    "MixPF": ("Pitch", "Focus"),
    "MixSF": ("Stable", "Focus"),
    "MixPM": ("Pitch", "Amp"),
}
GATE = "GX900"


def gatefit(x, col=40, q=0.9):
    center = np.median(x[:, col])
    lo, hi = np.quantile(abs(x[:, col] - center), [q - 0.2, q])
    return col, center, lo, hi


def weight(x, spec):
    col, center, lo, hi = spec
    return np.clip((abs(x[:, col] - center) - lo) / max(hi - lo, 1e-12), 0, 1)[:, None]


def gates(track, review):
    X, m, y, g, f = matrix(track, review)
    codes = (
        ["0"]
        if review
        else list(map(str, FOLDS))
        + ["".join(map(str, k)) for k in itertools.combinations(FOLDS, 2)]
    )
    detail = {}
    for code in codes:
        tr, va = masks(f, g, code)
        z = read(track, code, KINDS)
        assert np.array_equal(z["index"], np.flatnonzero(va))
        d, s = parts(z, "d"), parts(z, "s")
        out = {}
        for tag, (col, q, a, b) in GRID.items():
            spec = gatefit(X[tr & (y < 3)], col, q)
            if tag == GATE:
                detail[code] = list(spec)
            w = weight(X[va], spec)
            out["d" + tag] = d[a] * (1 - w) + d[b] * w
            out["s" + tag] = s["Align"]
        for tag, (a, b) in MEAN.items():
            out["d" + tag] = (d[a] + d[b]) / 2
            out["s" + tag] = s["Align"]
        savepred(state(track, code, "gate"), va, out)
    (RES / f"{track}_gate_{'review' if review else 'cv'}.json").write_text(
        json.dumps(detail, indent=2) + "\n"
    )


def lock(track):
    gates(track, False)
    names = BASIC + [
        "Gravity",
        "Invariant",
        "Ratios",
        "Shapes",
        "Cov",
        "Moderate",
        "Strong",
        "Linear",
        "Tight",
        "Tilt",
        "Gyro",
        "Motion",
        "Sway",
        "Clean",
        "Aug",
        "Align",
        "Pitch",
        "Amp",
        "AugStable",
        "Focus",
        *GRID,
        *MEAN,
    ]
    freeze(
        track,
        "extended",
        names,
        EXT,
        (
            "models",
            "metric",
            "data",
            "selectors_har",
            "geometry",
            "rotation",
            "refine",
            "advance",
            "flat",
            "predict",
        ),
    )


def output(track, review=False, flat=True):
    meta, out = assemble(track, review, EXT + (("flat",) if flat else ()))
    config = json.loads((RES / f"{track}_extended_lock.json").read_text())["winners"]
    out["Final"] = out[GATE]
    out["Nested2"] = np.full_like(out["LGB"], np.nan, dtype=float)
    for e in [0] if review else FOLDS:
        z = read(track, str(e), EXT)
        d, s = [parts(z, k) for k in NODES]
        win = config[str(e)]
        out["Nested2"][meta.fold == e] = combine(z["LGB"], d[win["d"]], s[win["s"]])
    assert np.isfinite(out["Nested2"]).all()
    for name, d, s in [
        ("OnlyD", "Final", "LGB"),
        ("OnlyS", "LGB", "Final"),
        ("Fixed", "AugStable", "Align"),
        ("NoAug", "Clean", "Gravity"),
        ("NoMetric", "Aug", "Aug"),
        ("NoGate", "Pitch", "Align"),
        ("SimpleMix", "MixPA", "Align"),
    ]:
        v = out["LGB"].astype(float).copy()
        v[:, :3] = out[d][:, :3]
        v[:, 3:5] = out[s][:, 3:5]
        out[name] = v
    return meta, out


if __name__ == "__main__":
    if sys.argv[2] == "freeze":
        lock(sys.argv[1])
    else:
        gates(sys.argv[1], True)
