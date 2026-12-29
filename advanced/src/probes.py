import numpy as np


def mag(z):
    return np.sqrt((z * z).sum(axis=-1))


def rolling(z, n=15):
    xs = np.lib.stride_tricks.sliding_window_view(z, n, axis=1)[:, ::5]
    return np.sqrt(xs.var(-1).sum(-1))


def quiet(z, n=15):
    e = rolling(z, n)
    p = np.sort(e, axis=1)
    return p[:, : p.shape[1] // 2].mean(1)
