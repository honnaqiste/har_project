import numpy as np
from scipy.spatial.transform import Rotation
from prepare import DATA, extract, joined


def cache(track):
    path = DATA / f"{track}_augment.npy"

    if track == "raw3":
        w = np.load(DATA / "windows_train.npy")
    else:
        _, _, w, _ = joined("train")
    # Paired rotations, both sensors at once. No training label used in the transform.
    r = np.random.default_rng(410)
    rotvec = r.normal(size=(len(w), 3)) * np.deg2rad([6, 12, 6])
    rot = Rotation.from_rotvec(rotvec).as_matrix()
    z = (w.reshape(len(w), -1, 3) @ rot.transpose(0, 2, 1)).reshape(w.shape)
    v = np.vstack([extract(z[i : i + 192])[0] for i in range(0, len(z), 192)])
    assert v.shape == (len(w), 561)
    np.save(path, v)

    pitch = Rotation.from_euler(
        "y", np.random.default_rng(659).choice([-1.0, 1.0], len(w)) * 15.0, degrees=True
    ).as_matrix()
    z = (w.reshape(len(w), -1, 3) @ pitch.transpose(0, 2, 1)).reshape(w.shape)
    np.save(
        DATA / f"{track}_pitch.npy",
        np.vstack([extract(z[j : j + 192])[0] for j in range(0, len(z), 192)]),
    )


if __name__ == "__main__":
    for t in ("raw3", "bridge"):
        cache(t)
