"""Window-local features inspired by Anguita et al. (2013), Tables 2–3.

Input shape (n,150,6), acceleration in g then angular velocity in rad/s.
Everything is computed within the supplied window, even the filter boundaries.
No population statistics, label, activity duration, session or ID enter this module.
"""

from itertools import combinations
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt
from scipy.special import xlogy

FS = 50
EPS = 1e-15
AXES = "XYZ"


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=np.abs(b) > EPS)


def burg(x):
    """Order-4 Burg AR polynomial omitting leading 1; remove the mean first."""
    f = b = x - x.mean(1, keepdims=True)
    a = np.ones_like(x[:, :1])
    for _ in range(4):
        f, b = f[:, 1:], b[:, :-1]
        k = np.clip(
            ratio(
                -2 * (f * b).sum(1, keepdims=True),
                (f * f + b * b).sum(1, keepdims=True),
            ),
            -1,
            1,
        )
        a = np.concatenate([a, np.zeros_like(k)], axis=1)
        a = a + k * a[:, ::-1]
        f, b = f + k * b, b + k * f
    return a[:, 1:]


def describe(x, base, spectral, add):
    """One 3-axis signal or a magnitude with shape (n,t,1)."""
    axis = AXES if x.shape[-1] == 3 else ["L2"]

    def put(key, v):
        for i, s in enumerate(axis):
            add(f"{base}.{key}.{s}", v[:, i])

    mu = x.mean(1)
    std = x.std(1)
    q1, median, q3 = np.quantile(x, [0.25, 0.5, 0.75], axis=1)
    p = ratio(np.abs(x), np.abs(x).sum(1, keepdims=True))
    put("mean", mu)
    put("std", std)
    put("mad", np.median(abs(x - median[:, None]), axis=1))
    put("max", x.max(1))
    put("min", x.min(1))
    add(f"{base}.sma", np.abs(x).sum(2).mean(1))
    put("energy", np.square(x).mean(1))
    put("iqr", q3 - q1)
    put("entropy", -xlogy(p, p).sum(1))
    if spectral:
        freq = np.arange(1, x.shape[1] + 1) * FS / (2 * x.shape[1])
        put("peakHz", freq[x.argmax(1)])
        put("meanHz", (p * freq[None, :, None]).sum(1))
        z = ratio(x - mu[:, None], std[:, None])
        put("skew", (z**3).mean(1))
        put("kurt", (z**4).mean(1) - 3)
        if len(axis) == 3:
            for a, s in enumerate(axis):
                for bins in (8, 4, 2):
                    for j, part in enumerate(np.array_split(x[:, :, a], bins, axis=1), 1):
                        add(f"{base}.band{j}of{bins}.{s}", np.square(part).sum(1))
    else:
        ar = burg(x)
        for i in range(4):
            put("ar" + str(i + 1), ar[:, i])
        z = ratio(x - mu[:, None], std[:, None])
        for i, j in combinations(range(len(axis)), 2):
            add(f"{base}.corr.{axis[i]}{axis[j]}", (z[:, :, i] * z[:, :, j]).mean(1))


def extract(windows):
    x = np.asarray(windows, dtype=float)
    if x.ndim != 3 or x.shape[1:] != (150, 6) or not len(x) or not np.isfinite(x).all():
        raise ValueError("需要非空、有限的 N × 150 × 6 信号")

    def low(x, hz):
        return sosfiltfilt(butter(3, hz, fs=FS, output="sos"), x, axis=1, padtype="even", padlen=75)

    clean = low(median_filter(x, size=(1, 3, 1), mode="reflect"), 20)
    acc, gyro = clean[:, :, :3], clean[:, :, 3:]
    gravity = low(acc, 0.3)
    body = acc - gravity

    def jerk(a):
        return np.gradient(a, 1 / FS, axis=1)

    vectors = dict(
        BodyAcc=body,
        GravityAcc=gravity,
        BodyAccJerk=jerk(body),
        BodyGyro=gyro,
        BodyGyroJerk=jerk(gyro),
    )
    signals = dict(vectors)
    for k, v in vectors.items():
        signals[k + "Mag"] = np.linalg.norm(v, axis=2, keepdims=True)
    data = {}

    def add(k, v):
        if k in data:
            raise ValueError(k)
        data[k] = v

    for k, v in signals.items():
        describe(v, "t" + k, False, add)
    for k, v in signals.items():
        if k not in {"GravityAcc", "GravityAccMag", "BodyGyroJerk"}:
            # Positive frequencies only. No zero padding or interpolation.
            spectrum = np.abs(np.fft.rfft(v, axis=1)[:, 1:]) / v.shape[1]
            describe(spectrum, "f" + k, True, add)
    g = gravity.mean(1)
    directions = {k: v.mean(1) for k, v in vectors.items() if k != "GravityAcc"}
    directions.update(zip(AXES, np.eye(3)))
    for name, d in directions.items():
        cos = ratio((g * d).sum(1), np.linalg.norm(g, axis=1) * np.linalg.norm(d, axis=-1))
        add("angle." + name + ".gravity", np.arccos(np.clip(cos, -1, 1)))
    X = np.column_stack(list(data.values()))
    if X.shape != (len(x), 561) or not np.isfinite(X).all():
        raise ValueError("Invalid features")
    return X, list(data)
