import numpy as np
from core import geometry
from spectrum import recover, SLOTS


def features(s, d):
    x = recover(s)
    return [
        x,
        geometry(x)[0],
        s[:, SLOTS],
        d[:, :36],
        d[:, :36][:, np.arange(36) % 12 >= 6],
        d[:, 36:52],
        d[:, 52:],
    ]
