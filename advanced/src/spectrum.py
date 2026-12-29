"""S561. Replace recoverable identities by gravity-referenced spectra."""

import numpy as np
from features import extract

MAGS = [200, 213, 226, 239, 252, 502, 515, 528, 541]


VECTORS = [0, 40, 80, 120, 160, 265, 344, 423]


SLOTS = (
    [j + 5 for j in MAGS] + [j + 6 for j in MAGS] + [j + 16 + k for j in VECTORS for k in range(3)]
)


BANDS = [
    (j + 37 + 14 * k + offset, j + 16 + k, n)
    for j in (265, 344, 423)
    for k in range(3)
    for offset, n in [(0, 8), (8, 4), (12, 2)]
]


SLOTS += [col for col, _, _ in BANDS]


assert len(set(SLOTS)) == len(SLOTS) == 69


def recover(V):
    x = V.copy()
    for j in MAGS:
        x[:, j + 5] = x[:, j]
        x[:, j + 6] = x[:, j] ** 2 + x[:, j + 1] ** 2
    for j in VECTORS:
        x[:, j + 16 : j + 19] = x[:, j : j + 3] ** 2 + x[:, j + 3 : j + 6] ** 2
    for col, ec, n in BANDS:
        x[:, col] = 75 * x[:, ec] - x[:, col + 1 : col + n].sum(axis=1)
    return x


def cross(w):
    """Gravity-aligned complex spectra from a Hann taper. +x unit is not required."""
    mean = w[:, :, :3].mean(1, keepdims=True)
    u = mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
    z = (w - w.mean(1, keepdims=True)) * np.hanning(150)[None, :, None]
    fft = np.fft.rfft(z, axis=1) / np.hanning(150).sum()
    a, b = fft[:, :, :3], fft[:, :, 3:]
    va, vb = [(u * d).sum(2, keepdims=True) for d in (a, b)]
    ha, hb = a - va * u, b - vb * u
    twist = np.cross(u, hb)
    omega = 2 * np.pi * np.arange(76)[None, :, None] / 3
    # Apparent gravity rate is u cross omega. Integrate only nonzero frequencies.
    tilt = twist / (1j * np.maximum(omega, 1e-12))
    resid = ha - tilt
    result = {}
    for group, qs in [("low", slice(1, 4)), ("step", slice(4, 8)), ("fast", slice(8, 19))]:

        def put(name, v):
            result[f"{group}.{name}"] = v

        def dot(x, y):
            return (x[:, qs] * y[:, qs].conj()).sum((1, 2))

        def norm(x):
            return np.sqrt(np.maximum(1e-30, dot(x, x).real))

        def den(p, q):
            return p / np.maximum(q, 1e-15)

        for key, r in [
            ("aV", va),
            ("aH", ha),
            ("wV", vb),
            ("wH", hb),
            ("tilt", tilt),
            ("residual", resid),
        ]:
            put(key, norm(r))
        for key, r, s in [
            ("aV_H", va, ha),
            ("wV_H", vb, hb),
            ("wV_aV", vb, va),
            ("wV_aH", vb, ha),
            ("wH_aV", hb, va),
            ("wH_aH", hb, ha),
            ("resid_tilt", resid, tilt),
            ("resid_aH", resid, ha),
            ("resid_aV", resid, va),
        ]:
            put(key, den(norm(r), norm(s)))
        for key, r, s in [
            ("acc_gyro_H", ha, hb),
            ("acc_turn_H", ha, twist),
            ("acc_gyro_V", va, vb),
            ("resid_turn_H", resid, twist),
        ]:
            coh = den(dot(r, s), norm(r) * norm(s))
            put(key + ".real", coh.real)
            put(key + ".imag", coh.imag)
    return np.column_stack(list(result.values())), list(result)


def encode(base, w):
    v = base.copy()
    a, names = cross(w)
    v[:, SLOTS] = a
    assert v.shape == (len(w), 561) and np.isfinite(v).all()
    return v, names


def transform(w):
    return encode(extract(w)[0], w)[0]
