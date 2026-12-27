"""Q561. In-window micro-motion features."""

import numpy as np
import spectrum

RATIOS = np.array(spectrum.SLOTS).reshape(3, 23)[:, 6:15].ravel().tolist()


ANGLES = list(range(554, 561))


SUMS = [j + 15 for j in [265, 344, 423]]


PAIRS = [j + 37 + 14 * k for j in [265, 344, 423] for k in range(3)]


PLACE = RATIOS + ANGLES + SUMS + [j + offset for j in PAIRS for offset in [11, 13]]


assert len(set(PLACE)) == 55


def restore(v):
    x = np.array(v, dtype=np.float64, copy=True)
    if x.ndim != 2 or x.shape[1] != 561 or not len(x) or not np.isfinite(x).all():
        raise ValueError("N × 561 finite values required")
    for j in np.array(spectrum.SLOTS).reshape(3, 23):
        i, k = [0, 2, 2, 2, 3, 3, 5, 5, 5], [1, 3, 0, 1, 0, 1, 4, 1, 0]
        x[:, j[6:15]] = x[:, j[i]] / np.maximum(x[:, j[k]], 1e-15)
    u = x[:, 40:43]
    for i, a in enumerate([x[:, j : j + 3] for j in (0, 80, 120, 160)] + list(np.eye(3))):
        den = np.linalg.norm(u, axis=1) * np.linalg.norm(a, axis=-1)
        cos = np.divide((u * a).sum(1), den, out=np.zeros(len(u)), where=den > 1e-15)
        x[:, 554 + i] = np.arccos(np.clip(cos, -1, 1))
    for j in SUMS:
        x[:, j] = x[:, j - 15 : j - 12].sum(1)
    for j in PAIRS:
        x[:, j + 11] = x[:, j + 6] + x[:, j + 7]
        x[:, j + 13] = x[:, j + 10] + x[:, j + 11]
    return x


def rms(z, axis=1):
    return np.sqrt((z * z).sum(-1).mean(axis))


def div(a, b):
    return a / np.maximum(b, 1e-12)


def signal(w):
    if w.ndim != 3 or w.shape[1:] != (150, 6) or not len(w) or not np.isfinite(w).all():
        raise ValueError("150 x 6")
    u = w[:, :, :3].mean(1, keepdims=True)
    u = div(u, np.linalg.norm(u, axis=-1, keepdims=True))

    def pair(z):
        z = z - z.mean(1, keepdims=True)
        h = (z * u).sum(-1, keepdims=True)
        return h, z - h * u

    return u, *pair(w[:, :, :3]), *pair(w[:, :, 3:])


def amplitudes(z):
    f = np.fft.rfft(z * np.hanning(150)[None, :, None], axis=1) / np.hanning(150).sum()
    return (abs(f) ** 2).sum(2)


def local(z, size):
    s = z.reshape(len(z), -1, size, z.shape[-1])
    return rms(s - s.mean(2, keepdims=True), 2)


def temporal(w, size=25):
    u, av, ah, gv, gh = signal(w)
    out = {}
    for name, z in [("v", gv), ("h", gh)]:
        for k in [1, 2, 5, 10, 25]:
            out[f"A.{name}.d{k}"] = div(rms(z[:, k:] - z[:, :-k]), rms(z))
        p = amplitudes(z)
        out[f"A.{name}.high_low"] = div(np.sqrt(p[:, 19:46].sum(1)), np.sqrt(p[:, 1:19].sum(1)))
    for name, z in zip(("av", "ah", "gv", "gh"), (av, ah, gv, gh)):
        e = local(z, size)
        p = div(e * e, (e * e).sum(1, keepdims=True))
        out[f"B.{name}.floor"] = np.quantile(e, 0.25, axis=1)
        out[f"B.{name}.persistence"] = div(np.median(e, axis=1), rms(z))
        out[f"B.{name}.peak"] = div(e.max(1), e.mean(1))
        out[f"B.{name}.entropy"] = -(p * np.log(np.maximum(p, 1e-30))).sum(1) / np.log(e.shape[1])
    return out


def encode(s, w, fn):
    out = s.copy()
    Z, names = fn(w)
    out[:, PLACE] = Z
    assert np.isfinite(out).all()
    return out, names
