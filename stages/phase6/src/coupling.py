import numpy as np
from core import div
from metric import variance


def moments(x):
    # All three axes; excess jerk divided by acceleration reflects spectral location.
    bands = np.stack(
        [x[:, j : j + 42].reshape(len(x), 3, 14)[:, :, :8] for j in (302, 381, 460)], axis=1
    )
    b = bands.sum(axis=2)
    norm = div(b, b.sum(2, keepdims=True))
    # Ratios across sensors and between the first and following bands
    v = [norm.reshape(len(x), -1), b.reshape(len(x), -1)]
    for i, j in [(1, 0), (2, 0), (2, 1)]:
        v += [div(b[:, i], b[:, j]), div(norm[:, i], norm[:, j])]
    v = np.column_stack(v)
    h = []
    for q in [bands[:, :, :, 0], bands[:, :, :, 1:3].sum(3), bands[:, :, :, 3:].sum(3)]:
        vv = q[:, :, 0]
        hh = q[:, :, 1:].sum(2)
        for i in range(3):
            h.extend((vv[:, i], hh[:, i], div(vv[:, i], hh[:, i])))
        for i, j in [(1, 0), (2, 0), (2, 1)]:
            h.extend([div(m[:, i], n[:, j]) for m in (vv, hh) for n in (vv, hh)])
    w = variance(x)
    phys = []
    for q in (w[:, 0], w[:, 1], w[:, 2], w[:, 3], w[:, 4]):
        phys.extend((q, div(q[:, 0], q[:, 1])))
    for i, j in [(3, 0), (3, 4), (3, 1), (0, 2), (4, 2), (0, 1)]:
        phys.append(div(w[:, i, :2, None], w[:, j, None, :2]).reshape(len(x), -1))
    # Low to high frequency variation in the short axis and the transverse plane
    for i, j in [(0, 2), (3, 4)]:
        phys.append(div(div(w[:, i, 0], w[:, j, 0]), div(w[:, i, 1], w[:, j, 1])))
    rate = []
    for i in (265, 344, 423):
        z = x[:, i : i + 37]
        rate.extend(
            [
                z[:, 25:31],
                div(z[:, 9:12], z[:, :3]),
                div(z[:, 3:6], z[:, :3]),
                div(z[:, 6:9], z[:, :3]),
            ]
        )
    for i in (502, 515, 528, 541):
        rate.extend([x[:, i + 9 : i + 11], div(x[:, i + 3], x[:, i])])
    return {
        "Power": v,
        "VH": np.column_stack(h),
        "Spin": np.column_stack(phys),
        "Rate": np.column_stack(rate),
    }
