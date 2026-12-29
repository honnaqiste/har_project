"""Window-local paired encodings. Only the 561 values of a single view go to each estimator."""

import numpy as np
from prepare import DATA, load
from spectrum import encode as spectral
from micro import encode
from delta import delta
from paths import pack
from serve7 import extra, vector


def build(t, split):
    x, _, _ = load(t, split)
    w = np.load(DATA / (("" if t == "raw3" else "bridge_") + f"windows_{split}.npy"))
    d = {k: np.empty_like(x) for k in ["spec", "Q", "flex"]}
    for i in range(0, len(w), 192):
        s = slice(i, i + 192)
        a = d["spec"][s] = spectral(x[s], w[s])[0]
        q = d["Q"][s] = encode(a, w[s], delta)[0]
        d["flex"][s] = pack(q, extra(w[s]))
    np.testing.assert_allclose(vector(w[::137]), d["flex"][::137], atol=1e-11, rtol=1e-10)
    for k, m in d.items():
        if not np.isfinite(m).all():
            raise ValueError(k)
        np.save(DATA / f"{t}_{split}_{k}.npy", m)
    print(t, split, "vectors", len(x), flush=True)


if __name__ == "__main__":
    for t in ["raw3", "bridge"]:
        for s in ["train", "test"]:
            build(t, s)
