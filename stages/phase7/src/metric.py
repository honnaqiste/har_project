from core import div
import numpy as np
from core import standard, sq


def distance(z, t):
    a, b = standard(z, t)
    x = np.vstack((a, b)).astype("f")
    return sq(x, x[: len(z)]) / a.shape[1]


def variance(x):
    u = x[:, 40:43]
    u = div(u, np.linalg.norm(u, axis=1, keepdims=True))
    stats = []
    for j in (0, 40, 80, 120, 160):
        z = x[:, j : j + 40]
        sd = z[:, 3:6]
        C = np.broadcast_to(np.eye(3), (len(x), 3, 3)).copy()
        for k, (i, h) in enumerate([(0, 1), (0, 2), (1, 2)]):
            C[:, i, h] = C[:, h, i] = z[:, 37 + k]
        C = C * sd[:, :, None] * sd[:, None, :]
        v = np.maximum(0, np.einsum("bi,bij,bj->b", u, C, u))
        total = (sd**2).sum(1)
        h = np.maximum(0, total - v)
        stats.append(np.column_stack((v, h, total)))
    return np.sqrt(np.stack(stats, axis=1))


def axes(x):
    z = variance(x)
    gyro = z[:, 3, 0]
    # Angular velocity around gravity divided by horizontal angular velocity,
    # acceleration and angular jerk. The ratios cancel amplitude units within a sensor.
    ratios = [div(gyro[:, None], z[:, i]) for i in [0, 1, 2, 3, 4]]
    core = np.column_stack((z[:, 3, :], *ratios))
    spec = []
    for i, j in [(3, 0), (3, 4), (3, 1), (4, 2), (0, 2), (0, 1)]:
        spec.append(div(z[:, i, :, None], z[:, j, None, :]).reshape(len(z), -1))
    for i in [0, 1, 2, 3, 4]:
        spec.extend([z[:, i], div(z[:, i, 0], z[:, i, 2])])
    return core, np.column_stack(spec)
