import numpy as np
from alternate import modified
from micro import PLACE
from resample import features


def motion(c, method="rot"):
    idx = np.flatnonzero(c.tr & (c.y < 3))
    a = c.s[idx]
    if method == "clean":
        return a, idx, c.y[idx], c.g[idx]
    b = modified(a, c.rot[idx] if method == "rot" else c.pt[idx])
    return np.vstack((a, b)), np.tile(idx, 2), np.tile(c.y[idx], 2), np.tile(c.g[idx], 2)


def base_static(c):
    a, b = c.split(c.s, c.aug)
    d, z = c.split(c.v[:, PLACE])
    return features(a, d), features(b, z)
