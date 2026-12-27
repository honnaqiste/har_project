import numpy as np
from spectrum import SLOTS

LEFT = np.setdiff1d(np.arange(561), SLOTS)


def posture(t, p):
    u = t[:, 40] / np.maximum(1e-12, np.linalg.norm(t[:, 40:43], axis=1))
    return np.column_stack(
        [
            np.repeat(p[:, None] / 3, 3, axis=1),
            np.repeat(((1 - p) * (u > np.cos(np.deg2rad(67.5))))[:, None] / 2, 2, axis=1),
            (1 - p) * (u <= np.cos(np.deg2rad(67.5))),
        ]
    )


def modified(V, rep):
    # Gravity-aligned spectra are invariant to one common proper rotation of all six axes.
    a = rep.copy()
    a[:, SLOTS] = V[:, SLOTS]
    return a
