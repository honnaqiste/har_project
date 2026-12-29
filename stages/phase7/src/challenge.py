"""Post-lock response to single-window perturbations, with no adaptation."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from micro import raw, signal
from paths import direction
from serve7 import vector, Predictor, extra
from sensors import distort
from prepare import RES, DATA


def challenge(t):
    p = Predictor(t)
    m = pd.read_csv(DATA / f"{t}_test.csv")
    w = raw(t, "test")
    tab = {}
    for k in ["Original", "Y-10", "Y-5", "Y+5", "Y+10", "Z-5", "Z+5", "Blur", "Sharp"]:
        if k == "Original":
            a = w
        elif k in ["Blur", "Sharp"]:
            a = distort(w, k)
        else:
            rot = Rotation.from_euler(k[0].lower(), float(k[1:]), degrees=True).as_matrix()
            a = (w.reshape(-1, 3) @ rot.T).reshape(w.shape)
        pred = []
        for i in range(0, len(w), 192):
            v = vector(a[i : i + 192])
            pred.extend(p.predict(v))
        tab[k] = np.array(pred)
        if k == "Original":
            assert np.array_equal(tab[k], pd.read_csv(RES / f"{t}_replay.csv").values.argmax(1) + 1)
        print(t, k, (tab[k] != m.y).sum(), flush=True)
    m = pd.concat((m, pd.DataFrame(tab)), axis=1)
    m.to_csv(RES / f"{t}_perturbed.csv", index=False)
    rows = []
    for k in tab:
        a = m.Original != m.y
        b = m[k] != m.y
        rows.append(
            dict(
                track=t,
                condition=k,
                n=len(m),
                errors=sum(b),
                acc=1 - b.mean(),
                flips=sum(m.Original != m[k]),
                fixed=sum(a & ~b),
                added=sum(~a & b),
                sit_stand=sum(b & m.y.isin([4, 5])),
                dynamic=sum(b & (m.y < 4)),
            )
        )
    return rows


def reverse(t):
    x = raw(t, "train")
    a = []
    for j in range(0, len(x), 150):
        w = x[j : j + 150]

        def point(w):
            _, av, _, gv, _ = signal(w)
            return direction(av[:, :, 0], gv[:, :, 0])

        angle = Rotation.from_rotvec([0.2, -0.3, 0.5]).as_matrix()
        u = (w.reshape(-1, 3) @ angle.T).reshape(w.shape)
        v = extra(w)
        r = extra(u)
        a.append(
            np.column_stack(
                [
                    point(w),
                    point(w[:, ::-1]),
                    point(u),
                    abs(v[:, :7] - r[:, :7]).max(1),
                    abs(v[:, 7:] - r[:, 7:]).max(1),
                ]
            )
        )
    b = np.vstack(a)
    assert abs(b[:, 0] + b[:, 1]).max() < 1e-10 and abs(b[:, 0] - b[:, 2]).max() < 1e-10
    return dict(
        track=t,
        n=len(b),
        area_reverse=abs(b[:, 0] + b[:, 1]).max(),
        area_rotation=abs(b[:, 0] - b[:, 2]).max(),
        static_rotation=b[:, 3].max(),
        gait_rotation=b[:, 4].max(),
        nonzero=sum(abs(b[:, 0]) > 1e-8),
    )


if __name__ == "__main__":
    tracks = ["raw3", "bridge"]
    pd.DataFrame([reverse(t) for t in tracks]).to_csv(RES / "physical_check.csv", index=False)
    pd.DataFrame([x for t in tracks for x in challenge(t)]).to_csv(
        RES / "challenge.csv", index=False
    )
