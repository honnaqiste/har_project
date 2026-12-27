"""Development comparison of angular roughness corrections, using both sensor copies."""

from base import jobs_for, execute
from primary import fields, base_static
from tune import PROFILES
from system6 import dist, svm
from stride import get_blocks
from subjects import collect, ratios
from data import DATA, state
import sys
import numpy as np
from time import perf_counter


def extras(c, keys):
    a = [k for k in keys if k[0] == "s"]
    v = get_blocks(c, a)
    for part in ["train", "test"] if c.review else ["train"]:
        with np.load(DATA / f"{c.t}_{part}_angles.npz") as z:
            for k in set(keys) - set(a) - {"None"}:
                v[k] = z[k] if part == "train" else np.vstack((v[k], z[k]))
    return v


KEYS = [
    "RollMin",
    "RollIQR",
    "RollL1",
    "RollMAD",
    "Rest",
    "Mix",
    "sL11",
    "sRough5",
    "sACFGV",
    "sFlex",
]


def run(info):
    t, e = info
    dst = state(t, e, "refine")
    if dst.exists():
        return
    start = perf_counter()
    c = fields(t, e)
    a, b = base_static(c)
    y, g = c.labels()
    v = extras(c, KEYS)
    v.update({k: z for k, z in ratios(c.v).items() if k in ["Axis", "Rhythm", "Time", "LocalAxis"]})
    opts = ["Quiet", "Split"]
    ds = [0, 0]
    for j, (x, z) in enumerate(zip(a[:-1], b[:-1])):
        d0 = dist(x, z)
        for i, key in enumerate(opts):
            ds[i] += PROFILES[key][j] * d0
    out = {}
    for key, d in zip(opts, ds):
        out[key] = svm(d, y, g, 5, 0.05)
        for name, u in v.items():
            other = dist(*c.split(u))
            for r in [0.05, 0.15, 0.25] if "Roll" in name else [0.08]:
                test = (1 - r) * d + r * other
                for cost, ga, label in [(5, 0.05, "Soft"), (3, 0.25, "Sharp")]:
                    out[key + name + str(round(r * 100)) + label] = svm(test, y, g, cost, ga)
    np.savez_compressed(dst, index=c.test, **out)
    print(t, e, len(out), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    execute(run, jobs_for(["cv"]), int(sys.argv[1]))
    collect("refine")
