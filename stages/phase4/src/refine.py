"""Exploratory sensitivity to perturbation type and metric. No augmented evaluation."""

import sys
import numpy as np
from scipy.spatial.transform import Rotation
from data import DATA, matrix, run, savepred, masks, state, NODES
from models import kernel, stable, balance
from geometry import standard, geometry
from prepare import extract, joined


def variants(track):
    path = DATA / f"{track}_style.npz"
    if path.exists():
        return
    w = np.load(DATA / "windows_train.npy") if track == "raw3" else joined("train")[2]
    rng = np.random.default_rng(659)
    # Rotation about a transverse axis leaves the corresponding axis component unchanged.
    rot = Rotation.from_euler("y", rng.choice([-1.0, 1.0], len(w)) * 15.0, degrees=True).as_matrix()
    pitch = (w.reshape(len(w), -1, 3) @ rot.transpose(0, 2, 1)).reshape(w.shape)
    # Simulate amplitude variation around a fixed local center, not a time warp.
    amp = np.exp(rng.normal(scale=0.18, size=(len(w), 1, 2))).repeat(3, axis=2)
    style = w.mean(1, keepdims=True) + (w - w.mean(1, keepdims=True)) * amp

    def make(z):
        return np.vstack([extract(z[j : j + 192])[0] for j in range(0, len(z), 192)])

    np.savez(path, pitch=make(pitch), amp=make(style))


def fit(args):
    track, e, refresh = args
    dest = state(track, e, "fine")
    if dest.exists() and not refresh:
        return
    X, m, y, g, f = matrix(track, e == "0")
    tr, va = masks(f, g, e)
    extra = np.load(DATA / f"{track}_style.npz")
    aug = np.load(DATA / f"{track}_augment.npy")
    out = {}
    for node, s in NODES.items():
        use = np.flatnonzero(tr & (y >= s.start) & (y < s.stop))
        label = y[use] - s.start
        ids = g[use]
        x, b = X[use], X[va]
        for name, variant in [("Pitch", extra["pitch"]), ("Amp", extra["amp"]), ("AugStable", aug)]:
            q = np.vstack([x, variant[use]])
            yy, gg = np.tile(label, 2), np.tile(ids, 2)
            w = balance(yy, gg)
            a, t = standard(q, b)
            if name == "AugStable":
                h = stable(a, yy, gg)
                out[node + name] = kernel(a * h, t * h, yy, 5, 0.35, w)
                # Directional ablation. Keep total 561-dim input fixed.
                if node == "d":
                    keep = np.r_[0:40, 80:213, 226:558]
                    out[node + "Focus"] = kernel(
                        a[:, keep] * h[keep], t[:, keep] * h[keep], yy, 5, 0.35, w
                    )
                else:
                    inv, rat = geometry(q)
                    invt, ratt = geometry(b)
                    ii, jj = standard(inv, invt)
                    rr, ss = standard(rat, ratt)

                    def cat(z, u, v):
                        n = z.shape[1] + u.shape[1] + v.shape[1]
                        return np.column_stack(
                            [
                                t * np.sqrt(c * n / t.shape[1])
                                for t, c in [(z, 0.25), (u, 0.5), (v, 0.25)]
                            ]
                        )

                    out[node + "Focus"] = kernel(cat(a, ii, rr), cat(t, jj, ss), yy, 5, 0.35, w)
            else:
                out[node + name] = kernel(a, t, yy, 5, 0.35, w)
    savepred(dest, va, out)
    print(track, e, flush=True)


if __name__ == "__main__":
    variants(sys.argv[1])
    run(fit)
