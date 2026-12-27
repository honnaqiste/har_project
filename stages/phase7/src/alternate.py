import numpy as np
from core import standard
from spectrum import SLOTS
from sklearn.svm import SVC
from core import balance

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


def group(x, t, y, g):
    a, b = standard(x[:, LEFT], t[:, LEFT])
    c = SVC(C=5, gamma=0.35 / a.shape[1]).fit(a, y < 3, sample_weight=balance(y, g))
    return posture(t, (c.decision_function(b) > 0).astype(float))


def modified(V, rep):
    # Gravity-aligned spectra are invariant to one common proper rotation of all six axes.
    a = rep.copy()
    a[:, SLOTS] = V[:, SLOTS]
    return a
