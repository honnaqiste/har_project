"""Noninteractive acceptance. Reread raw signals, encoded windows and serialized support vectors."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from prepare import ROOT, DATA, RES
from micro import PLACE, restore, raw, transform
from delta import delta
from serve import Classifier, encode
from repeat import FOUR
from selection import verify


def verify_inputs(t, part, rows):
    M, Q, S = [np.load(DATA / f"{t}_{part}_{k}.npy") for k in ["M", "Q", "spec"]]
    w = raw(t, part)
    assert all(x.shape == (len(w), 561) and np.isfinite(x).all() for x in [M, Q, S])
    j = np.random.default_rng(602).choice(len(w), size=48, replace=False)
    r = Rotation.from_rotvec([0.15, -0.3, 0.1]).as_matrix()
    u = (w[j].reshape(len(j), -1, 3) @ r.T).reshape(-1, 150, 6)
    rest = np.setdiff1d(np.arange(561), PLACE)
    for method, x, fn in [("M561", M, transform), ("Q561", Q, encode)]:
        err = np.max(abs(restore(x) - S))
        assert np.array_equal(x[:, rest], S[:, rest]) and err < 1e-11
        a = fn(w[j])
        assert np.allclose(a, x[j], rtol=1e-10, atol=1e-10)
        rot = np.max(abs(a[:, PLACE] - fn(u)[:, PLACE]))
        shift = np.max(abs(fn(w[j][::-1])[::-1] - a))
        single = np.max(abs(fn(w[j][:1]) - a[:1]))
        assert rot < 1e-7 and max(shift, single) < 1e-9
        rows.append(
            dict(
                track=t,
                part=part,
                method=method,
                n=len(x),
                width=x.shape[1],
                reconstruction=err,
                rotation=rot,
                n_checked=len(j),
                order=shift,
                single=single,
            )
        )
    # Exact reversal leaves the increment summaries unchanged, no claim for arbitrary reordering.
    q = delta(w[j])[0]
    r = delta(w[j, ::-1])[0]
    assert np.allclose(q, r, rtol=1e-7, atol=1e-9)


def validate(t, records):
    sel = verify(t)["0"]
    model = Classifier(t)
    w = raw(t, "test")
    p = np.load(DATA / f"{t}_test_Q.npy")
    sc = np.load(RES / f"{t}_review_scores.npz")
    h = pd.read_csv(RES / f"{t}_review_windows.csv")
    ids = np.where((h.Spectrum != h.y) & (h.Quartet == h.y) & h.y.isin([4, 5]))[0]
    if len(ids) == 0:
        ids = np.where(h.Spectrum != h.Quartet)[0]
    i = int(ids[0]) if len(ids) else 0
    for k, v in [("150x6", w[i]), ("Q561", p[i : i + 1])]:
        np.savetxt(ROOT / "examples" / f"{t}_{k}.csv", v, delimiter=",", fmt="%.17g")
    names = ["Quartet", "Compact", "Nested", *FOUR]
    j = np.random.default_rng(4).choice(len(w), size=40, replace=False)
    direct = model.scores(encode(w[j]), names)
    one = model.scores(encode(w[i : i + 1]), names)
    buf = [model.scores(p[s : s + 128], names) for s in range(0, len(p), 128)]
    for k in names:
        q = np.vstack([b[k] for b in buf])
        z = q.argmax(1) + 1
        mismatch = int((h[k].values != z).sum())
        err = np.max(abs(sc[k] - q))
        direct_diff = np.max(abs(q[j] - direct[k]))
        single = np.max(abs(q[i] - one[k][0]))
        print(t, k, mismatch, err, direct_diff, single, flush=True)
        assert (
            mismatch == 0
            and err < 1e-4
            and max(direct_diff, single) < 1e-4
            and np.all(np.isfinite(q))
        )
        if k in sel:
            assert np.array_equal(pd.read_csv(RES / f"{t}_review_all.csv")[sel[k]].values, z)
        records.append(
            dict(
                track=t,
                model=k,
                n=len(q),
                mismatch=mismatch,
                max_delta=err,
                one_delta=single,
                raw_delta=direct_diff,
                raw_n=len(j),
            )
        )
    return dict(
        track=t,
        row=int(h.row[i]),
        subject=int(h.subject[i]),
        truth=int(h.y[i]),
        Spectrum=int(h.Spectrum[i]),
        **{k: int(h[k][i]) for k in names},
    )


if __name__ == "__main__":
    rec = []
    check = []
    rows = []
    for t in ["raw3", "bridge"]:
        for s in ["train", "test"]:
            verify_inputs(t, s, check)
        rows.append(validate(t, rec))
    pd.DataFrame(rows).to_csv(ROOT / "examples/expected.csv", index=False)
    pd.DataFrame(check).to_csv(RES / "input_check.csv", index=False)
    pd.DataFrame(rec).to_csv(RES / "replay.csv", index=False)
