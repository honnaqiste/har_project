"""Single-window candidates. The precomputed dictionary never enters a classifier as a matrix."""

import numpy as np
from scipy.ndimage import gaussian_filter1d as gauss
from scipy.signal import butter, sosfiltfilt
from paths import compass, direction, gait
from micro import signal, rms, div, raw, local
from prepare import DATA
import sys


def mag(z):
    return np.sqrt((z * z).sum(axis=-1))


def unit(z):
    return div(z, mag(z)[..., None])


def d(z, k):
    return z[:, k:] - z[:, :-k]


def smooth(z, s):
    return gauss(z, s, axis=1, mode="reflect")


def low(z, hz):
    return sosfiltfilt(butter(3, hz, fs=50, output="sos"), z, axis=1, padtype="even", padlen=75)


def rel(x, y):
    return div((x * y).sum((1, 2)), x.shape[1] * rms(x) * rms(y))


def power(z, k):
    return np.mean(mag(d(z, k)) ** 2, axis=1)


def q(z, n=0.5):
    return np.quantile(z, n, axis=1)


def col(*vs):
    return np.column_stack(vs)


def projection(z, axis):
    return (z * axis).sum(-1)


def acf(z, k):
    return rel(z[:, k:], z[:, :-k])


def rolling(z, n=15):
    xs = np.lib.stride_tricks.sliding_window_view(z, n, axis=1)[:, ::5]
    return np.sqrt(xs.var(-1).sum(-1))


def quiet(z, n=15):
    e = rolling(z, n)
    p = np.sort(e, axis=1)
    return p[:, : p.shape[1] // 2].mean(1)


def integral(z):
    m = np.cumsum(z, axis=1)
    return m - m.mean(1, keepdims=True)


def apparent(u, gh):
    r = np.cross(u, gh)
    return (integral(r) - r / 2) / 50


def signed(a, b):
    return np.arctan2(a, b) / np.pi


def paired(a):
    x, y, z, w = a
    return col(x, y, z, w, div(z, w), div(x, y), div(z, y))


def drift(z):
    diff = mag(d(z, 1))
    return col(
        *(div(mag(d(z, k)).mean(1), k * diff.mean(1)) for k in [3, 8, 15, 30, 45, 60]),
        div(mag(z[:, -1] - z[:, 0]), diff.sum(1)),
    )


def trace(z):
    a = z.reshape(len(z), -1, 10, z.shape[-1])
    e = rms(a - a.mean(2, keepdims=True), 2)
    p = div(e, (e.sum(1, keepdims=True)))
    time = np.linspace(-1, 1, e.shape[1])
    return col(
        p @ time,
        div(e[:, :7].mean(1), e[:, 8:].mean(1)),
        p.max(1),
        np.argmax(p, axis=1),
        np.abs(p[:, 1:] - p[:, :-1]).sum(1),
        (p * p).sum(1),
        np.sqrt(np.maximum(0, p @ (time * time) - (p @ time) ** 2)),
    )


def area(u, a, b):
    # rotation-invariant signed area and directed lag relations
    values = []
    for k in (1, 5, 15):
        den = rms(a) * rms(b)
        values += [
            div(((a[:, :-k] * b[:, k:]) - (a[:, k:] * b[:, :-k])).sum(-1).mean(1), den),
            div(
                projection(np.cross(a[:, :-k], b[:, k:]) - np.cross(a[:, k:], b[:, :-k]), u).mean(
                    1
                ),
                den,
            ),
        ]
    return col(*values)


def probe(w):
    u, av, ah, gv, gh = signal(w)
    zs = [av, ah, gv, gh]
    s = {}
    g = {}
    main = compass(w)
    s["ABC"] = main[:, :7]
    g["Period"] = main[:, 7:]
    for name, z in zip(["AV", "AH", "GV", "GH"], zs):
        e = mag(z)
        s["Struct" + name] = col(
            *(
                div(power(z, k2), power(z, k))
                for k, k2 in [(1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (1, 15)]
            )
        )
        s["Shape" + name] = col(
            *(div(q(mag(d(z, k)), 0.25), q(mag(d(z, k)), 0.75)) for k in [1, 2, 4, 7, 11, 16, 25])
        )
        s["Scale" + name] = col(
            *(
                div(rms(d(smooth(z, sig), 1)), rms(smooth(z, sig)))
                for sig in [0.4, 0.8, 1.2, 2.0, 3.0, 4.0, 6.0]
            )
        )
        s["ACF" + name] = col(*(acf(z, k) for k in [1, 2, 4, 7, 12, 20, 32]))
        s["Quiet" + name] = col(*(quiet(z, k) for k in [6, 10, 15, 20, 30, 40, 50]))
        s["Drift" + name] = drift(integral(z))
        s["Trace" + name] = trace(z)
        s["Hurst" + name] = col(
            *(div(q(mag(d(z, 2 * k))), q(mag(d(z, k)))) for k in [1, 2, 3, 5, 8, 13, 21])
        )
    for cut in [3, 6, 10, 15, 20]:
        s["Low" + str(cut)] = paired([div(rms(d(low(z, cut), 1)), rms(low(z, cut))) for z in zs])
        s["Noise" + str(cut)] = paired([rms(z - low(z, cut)) for z in zs])
        s["Focus" + str(cut)] = paired([div(rms(z - low(z, cut)), rms(z)) for z in zs])
    for k in [1, 2, 3, 5, 10]:
        s["Joint" + str(k)] = paired([div(rms(d(z, k)), rms(z)) for z in zs])
        s["Bottom" + str(k)] = paired([q(mag(d(z, k)), 0.25) for z in zs])
        s["L1" + str(k)] = paired([div(q(mag(d(z, k))), q(mag(z))) for z in zs])
        s["Rough" + str(k)] = paired([div(rms(d(d(z, k), k)), rms(d(z, k))) for z in zs])
    v = av[:, :, 0]
    y = gv[:, :, 0]
    s["Signed"] = col(*(direction(v, np.roll(y, -j, axis=1)) for j in [-6, -3, -1, 0, 1, 3, 6]))
    s["HArea"] = area(u, ah, gh)
    s["HAreaInt"] = area(u, integral(ah), integral(gh))
    s["AreaV"] = col(
        *(direction(z[:, :, 0], mag(k)) for z in [av, gv] for k in [ah, gh]),
        direction(v, y),
        direction(mag(ah), mag(gh)),
    )
    s["AbsArea"] = abs(s["AreaV"])
    t = apparent(u, gh)
    s["Balance"] = col(
        *(div(rms(ah - s * t), rms(ah)) for s in [1, -1]),
        rel(ah, t),
        rel(ah, np.cross(u, t)),
        rms(t),
        div(rms(t), rms(ah)),
        div(rms(t), rms(gv)),
    )
    s["Floor"] = paired([quiet(z) for z in zs])
    s["Baseline"] = paired([div(quiet(z), rms(z)) for z in zs])
    s["Variability"] = paired([div(quiet(z, 10), quiet(z, 40)) for z in zs])
    s["Flex"] = paired([div(quiet(d(z, 1)), quiet(z)) for z in zs])
    s["Steady"] = paired([div(quiet(d(z, 5)), quiet(z)) for z in zs])
    s["SNR"] = paired([div(quiet(z), quiet(d(z, 2))) for z in zs])
    for cut in [1, 2, 4, 8]:
        vec = smooth(w[:, :, :3], 50 / (cut * 6.28))
        r = unit(vec)
        gyr = w[:, :, 3:] - w[:, :, 3:].mean(1, keepdims=True)
        rate = 50 * np.gradient(r, axis=1)
        turn = np.cross(r, smooth(gyr, 50 / (cut * 6.28)))
        rem = rate - turn
        s["Physics" + str(cut)] = col(
            rms(turn),
            rms(rem),
            div(rms(turn), rms(rate)),
            rel(rate, turn),
            div(quiet(turn), quiet(rate)),
            rel(r, turn + rate),
            div(rms(rem), rms(gv)),
        )
    # Global spectra on a fine frequency grid, restricted to plausible stepping frequencies.
    x = [v, mag(ah), y, mag(gh), mag(w[:, :, :3]) - 1, mag(w[:, :, 3:])]
    win = np.hanning(150)
    spec = [np.fft.rfft((z - z.mean(1, keepdims=True)) * win, n=300, axis=1) for z in x]
    n = np.arange(len(w))
    for ref, tag in [(0, "V"), (3, "H"), (4, "T")]:
        k = abs(spec[ref][:, 7:18]).argmax(1) + 7

        def bands(j, l=1):
            return spec[j][n, k * l]

        u0 = bands(0)
        for j in (1, 2, 3, 5):
            b = bands(j)
            p = u0 * b.conj()
            f = bands(0, 2) * np.conj(bands(j, 2))
            g["Phase" + tag + str(j)] = col(
                div(p.real, abs(p)), div(p.imag, abs(p)), div(f.real, abs(f)), div(f.imag, abs(f))
            )
        g["Harm" + tag] = col(
            k,
            div(abs(bands(0, 2)), abs(u0)),
            div(abs(bands(3, 2)), abs(bands(3))),
            div(abs(bands(5, 2)), abs(bands(5))),
        )
        p = bands(0, 2) * u0.conj() ** 2
        g["Cycle" + tag] = col(
            div(p.real, abs(p)),
            div(p.imag, abs(p)),
            div(abs(bands(0, 3)), abs(u0)),
            div(abs(bands(0, 4)), abs(u0)),
        )
    for j, x0 in enumerate(x):
        a = x0 - x0.mean(1, keepdims=True)
        b = d(a, 1)

        def skew(k):
            return div((k**3).mean(1), (k * k).mean(1) ** 1.5)

        def asym(k):
            return div(np.maximum(0, k).max(1), np.maximum(0, -k).max(1))

        g["Impact" + str(j)] = col(skew(a), skew(b), asym(a), asym(b))
        g["Step" + str(j)] = gait(a, mag(gh))
    for key, tab, mx in [("s", s, 7), ("d", g, 4)]:
        assert all(v.ndim == 2 and v.shape[1] <= mx and np.isfinite(v).all() for v in tab.values())
    return {"s" + k: v for k, v in s.items()} | {"d" + k: v for k, v in g.items()}


def build(t, part="train"):
    w = raw(t, part)
    out = [probe(w[i : i + 200]) for i in range(0, len(w), 200)]
    vals = {k: np.vstack([a[k] for a in out]) for k in out[0]}
    np.savez(DATA / f"{t}_{part}_probes.npz", **vals)
    print(t, part, len(vals), flush=True)


if __name__ == "__main__":
    for t in ("raw3", "bridge"):
        build(t, sys.argv[1])
