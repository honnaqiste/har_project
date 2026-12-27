"""Low-dimensional ablation of kernel curvature, feature groups and sample weights."""

from time import perf_counter
import numpy as np
from delta import pieces
from system6 import Context, dist, svm, write
from data import run, state
from core import balance
from domain import inner_margins

# order: raw, geometry, spectrum, all innovations, gyro subset, local, three amplitudes
PROFILES = {
    "Ref": (0.182, 0.273, 0.245, 0.30, 0, 0, 0),
    "Gyro": (0.182, 0.273, 0.245, 0, 0.30, 0, 0),
    "Split": (0.182, 0.273, 0.245, 0.15, 0.15, 0, 0),
    "Raw": (0.42, 0.13, 0.15, 0.30, 0, 0, 0),
    "Spin": (0.42, 0.13, 0.15, 0, 0.30, 0, 0),
    "Even": (0.30, 0.20, 0.20, 0.15, 0.15, 0, 0),
    "Half": (0.26, 0.24, 0.25, 0.125, 0.125, 0, 0),
    "Quiet": (0.26, 0.18, 0.18, 0.10, 0.18, 0.10, 0),
    "Local": (0.20, 0.22, 0.16, 0.20, 0.10, 0.12, 0),
    "Floor": (0.26, 0.22, 0.20, 0.09, 0.12, 0.06, 0.05),
    "Light": (0.28, 0.30, 0.25, 0.07, 0.10, 0, 0),
    "Heavy": (0.20, 0.16, 0.19, 0.15, 0.30, 0, 0),
    "Old": (0.26, 0.39, 0.35, 0, 0, 0, 0),
}
HYPER = {
    "Mid": (1, 0.10),
    "Soft": (5, 0.05),
    "Wide": (10, 0.02),
    "Thin": (2, 0.12),
    "Sharp": (3, 0.25),
}


def bundle(c, aug=True):
    v = pieces(c, aug)
    v["J"] = tuple(a[:, np.arange(36) % 12 >= 6] for a in v["D"])
    return [v[k] for k in ["O", "G", "S", "D", "J", "L", "R"]]


def mix(bank, w):
    assert abs(sum(w) - 1.0) < 1e-8
    return sum(z * b for z, b in zip(bank, w) if b)


def run_tune(args):
    t, e, f = args
    start = perf_counter()
    if state(t, e, "tune").exists() and not f:
        return
    c = Context(t, e, "Q")
    y, g = c.labels()
    bank = [dist(*a) for a in bundle(c)]
    out = {}
    m, _ = inner_margins(c)
    hit = (m[:, 2] * (1 - 2 * c.Y)) < 0
    w = balance(y, g)
    for family, mixdata in PROFILES.items():
        d = mix(bank, mixdata)
        for name, (cost, gamma) in HYPER.items():
            out[family + name] = svm(d, y, g, cost, gamma)
        if family in ["Ref", "Gyro", "Even", "Quiet", "Raw", "Split"]:
            for suffix, k in [
                ("Unit", np.ones(len(w))),
                ("Hard", w * (1 + np.tile(hit, 2))),
                ("Root", np.sqrt(w)),
            ]:
                out[family + suffix] = svm(d, y, g, 5, 0.05, w=k / k.mean())
    write(c, "tune", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(run_tune)
