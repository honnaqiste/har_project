"""Signal-level paired interventions. No learned quantity enters the transformations."""

from base import DATA, runpool, save
from features import extract
import numpy as np
from scipy.spatial.transform import Rotation


def scenarios():
    yield "clean", "clean", 0, "-", 0
    for d in (10, 30, 60):
        for axis in "XYZ":
            for sgn in (-1, 1):
                yield f"rot{d}_{axis}{sgn:+d}", "rotation", d, axis, sgn
    for sigma in (2, 10, 50):
        for seed in (1801, 1802, 1803):
            yield f"noise{sigma}_{seed}", "noise", sigma, "-", seed
    for i, name in enumerate(["accX", "accY", "accZ", "gyroX", "gyroY", "gyroZ"]):
        yield "lost_" + name, "lost", 0, name, i
    for seed in (1901, 1902, 1903):
        yield f"mixed_{seed}", "mixed", 30, "oblique", seed


AUG = ["rotation", "noise", "joint"]


def rotate(w, R):
    # R acts on column vectors. Same map at every time for both physical sensors.
    mats = w.reshape(len(w), -1, 3)
    return np.matmul(mats, np.swapaxes(R, -1, -2)).reshape(w.shape)


def noise(w, mg, rng):
    return w + rng.normal(size=w.shape) * (mg / 1000.0) * np.array([1, 1, 1, 2, 2, 2])


def change(w, item):
    name, kind, d, a, s = item
    if kind == "rotation":
        return rotate(w, Rotation.from_euler(a, d * s, degrees=True).as_matrix())
    if kind == "noise":
        return noise(w, d, np.random.default_rng(s))
    if kind == "lost":
        z = w.copy()
        z[:, :, s] = 0
        return z
    if kind == "mixed":
        rng = np.random.default_rng(s)
        r = rng.standard_normal((len(w), 3))
        R = Rotation.from_rotvec(
            d * r / np.linalg.norm(r, axis=1, keepdims=True), degrees=True
        ).as_matrix()
        return noise(rotate(w, R), 10, rng)
    if kind == "aug":
        rg = np.random.default_rng(230901)
        if a in ("rotation", "joint"):
            # one independent random direction and sign per window, bounded training angle
            vec = (
                np.eye(3)[rg.integers(0, 3, len(w))]
                * rg.choice([1.0, -1.0], (len(w), 1))
                * rg.uniform(5, 30, (len(w), 1))
            )
            w = rotate(w, Rotation.from_rotvec(vec, degrees=True).as_matrix())
        if a in ("noise", "joint"):
            w = noise(w, 10, np.random.default_rng(230902))
        return w
    raise KeyError(kind)


def job(item):
    name, kind, d, a, s = item
    w = np.load(DATA / "windows_train.npy")
    if kind != "aug":
        w = np.concatenate((w, np.load(DATA / "windows_test.npy")))
    z = change(w, item)
    if kind == "rotation":
        assert np.allclose(
            np.linalg.norm(z.reshape(-1, 3), axis=1),
            np.linalg.norm(w.reshape(-1, 3), axis=1),
            atol=1e-10,
        )
    x = np.vstack([extract(z[i : i + 192])[0] for i in range(0, len(z), 192)])
    assert x.shape == (len(w), 561) and np.isfinite(x).all()
    np.save(DATA / f"z_{name}.npy", x)
    print(name, len(w), flush=True)
    return dict(scenario=name, kind=kind, level=d, axis=a, replicate=s, n=len(w))


if __name__ == "__main__":
    todo = [("aug_" + k, "aug", 0, k, 0) for k in AUG] + list(scenarios())[1:]
    save("perturbations", runpool(job, todo))
