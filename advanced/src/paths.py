import numpy as np
from micro import PLACE, div
from spectrum import SLOTS

GROUPS = np.array(SLOTS).reshape(3, 23)


FREE = np.r_[200, 213, 226, 239, 252, GROUPS[:, 21]]


SPARE = np.r_[FREE, PLACE[-3:]]


assert len(set(SPARE)) == 11 and not set(FREE) & set(PLACE)


def unpack(x):
    if x.ndim != 2 or x.shape[1] != 561 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("finite N x 561 required")
    v = x.copy()
    for i, k in zip([0, 40, 80, 120, 160], FREE[:5]):
        v[:, k] = np.sqrt(np.maximum(0, (x[:, i : i + 6] ** 2).sum(1) - x[:, k + 1] ** 2))
    for j in GROUPS:
        v[:, j[21]] = x[:, j[17]] * x[:, j[1]] / np.maximum(x[:, j[5]], 1e-15)
    v[:, PLACE[-3:]] = 0
    return v


def pack(q, other):
    assert other.shape == (len(q), 11)
    x = q.copy()
    x[:, SPARE] = other
    return x


def gait(v, h):
    ks = np.arange(17, 46)
    corr = []
    for k in ks:
        a = v[:, :-k]
        b = v[:, k:]
        corr.append(div((a * b).sum(1), np.sqrt((a * a).sum(1) * (b * b).sum(1))))
    p = np.stack(corr, axis=1)
    lag = ks[p.argmax(1)]
    z = np.exp((-2j * np.pi) * np.arange(150)[None, :] / lag[:, None]) * np.hanning(150)
    x = (v * z).sum(1)
    t = ((h - h.mean(1, keepdims=True)) * z).sum(1)
    x2 = (v * z * np.exp((-2j * np.pi) * np.arange(150)[None, :] / lag[:, None])).sum(1)
    return np.column_stack(
        [lag, p.max(1), div(abs(x2), abs(x)), div((x * t.conj()).real, abs(x) * abs(t))]
    )
