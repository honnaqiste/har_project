"""Train-only densification of the annotated window grid. Inference still uses one 150-point window."""

import numpy as np
from data import DATA, matrix
from prepare import RES, extract
from micro import raw, encode
import spectrum
from delta import delta
from scipy.spatial.transform import Rotation


def more(t):
    _, m, y, g, f = matrix(t)
    w = raw(t, "train")
    h = 75 if t == "raw3" else 64
    j = np.arange(len(y) - 1)
    ok = (y[:-1] == y[1:]) & (g[:-1] == g[1:]) & np.isin(y[:-1], [3, 4])
    if t == "raw3":
        ok &= (
            (m.experiment.diff().values[1:] == 0)
            & (m.segment_start.diff().values[1:] == 0)
            & (m.start0.diff().values[1:] == h)
        )
    else:
        ok &= m.row.diff().values[1:] == 1
    i = j[ok]
    assert np.array_equal(w[i, h:], w[i + 1, :-h]) and np.array_equal(f[i], f[i + 1])
    q = np.concatenate((w[i], w[i + 1, -h:]), axis=1)
    m.loc[i, ["row", "subject", "y", "fold"]].assign(
        next_row=m.row.values[i + 1], offset=h // 2
    ).to_csv(RES / f"{t}_shift.csv", index=False)
    tab = {"index": i}
    for tag, step in [("middle", h // 2), ("early", h // 3), ("late", 2 * h // 3)]:
        a = q[:, step : step + 150]
        v = np.vstack([encode(spectrum.transform(b), b, delta)[0] for b in np.array_split(a, 12)])
        assert v.shape == (len(i), 561)
        tab[tag] = v
    np.savez(DATA / f"{t}_shift.npz", **tab)
    sel = np.flatnonzero(np.isin(y, [3, 4]))
    rng = np.random.default_rng(410)
    vec = rng.normal(size=(len(w), 3))[sel]
    a = w[sel]
    tab = {"index": sel}
    for key, sd in [
        ("soft", [3, 6, 3]),
        ("wide", [12, 20, 12]),
        ("axis", [3, 3, 12]),
        ("tilt", [3, 18, 3]),
    ]:
        rot = Rotation.from_rotvec(vec * np.deg2rad(sd)).as_matrix()
        b = (a.reshape(len(a), -1, 3) @ rot.transpose(0, 2, 1)).reshape(a.shape)
        tab[key] = np.vstack([extract(p)[0] for p in np.array_split(b, 12)])
    np.savez(DATA / f"{t}_pose.npz", **tab)
    print(t, len(i), len(sel), flush=True)


if __name__ == "__main__":
    for t in ["raw3", "bridge"]:
        more(t)
