"""Independent refits using the exported architecture. No tuning in these checks."""

from concurrent.futures import ProcessPoolExecutor
from scipy.spatial.transform import Rotation
import numpy as np
import pandas as pd
import argparse
from predict import arrays, fit_bank, predict
from prepare import ROOT, DATA, RES, extract
from data import FOLDS
from core import combine


def suffix(original):
    return "_F" if original else ""


def variants(k):
    w = np.load(DATA / "windows_train.npy")

    def rot(r):
        a = (w.reshape(len(w), -1, 3) @ r.as_matrix().transpose(0, 2, 1)).reshape(w.shape)
        return np.vstack([extract(a[i : i + 192])[0] for i in range(0, len(a), 192)])

    return (
        rot(
            Rotation.from_rotvec(
                np.random.default_rng(410 + k).normal(size=(len(w), 3)) * np.deg2rad([6, 12, 6])
            )
        ),
        rot(
            Rotation.from_euler(
                "y", np.random.default_rng(659 + k).choice([-1.0, 1.0], len(w)) * 15, degrees=True
            )
        ),
    )


def fit(job):
    kind, j, original = job
    dest = DATA / f"repeat_{kind}_{j}{suffix(original)}.npz"
    if dest.exists():
        return
    v, y, g, f, r, p = arrays("raw3", original)
    if kind == "person":
        m = g
    else:
        seed, j = divmod(j, 10)
        if seed:
            with np.load(DATA / f"reps_{seed}.npz") as z:
                r, p = z["rot"], z["pitch"]
        m = f
    tr, va = m != j, m == j
    assert not set(g[tr]) & set(g[va])
    model = fit_bank(v[tr], y[tr], g[tr], r[tr], p[tr], original)
    score = predict(model, v[va])
    a = predict(model, v[va][:1])
    assert abs(a - score[:1]).max() < 1e-4 and a.argmax() == score[0].argmax()
    if kind == "fold" and seed == 0:
        with np.load(DATA / f"raw3_{j}_alt.npz") as z:
            b = combine(z["rS561"], z["vDMix"], z["vSMixReg"])
            if original:
                with (
                    np.load(DATA / f"raw3_{j}_ref.npz") as ref,
                    np.load(DATA / f"raw3_{j}_phys.npz") as phys,
                    np.load(DATA / f"raw3_{j}_static.npz") as st,
                ):
                    b = combine(
                        z["rS561"],
                        phys["dSpin50Tilt"] + phys["dVH50Mid"] - ref["dyn"],
                        (phys["sFineVR2"] + st["sLap"]) / 2,
                    )
            print(
                "refit",
                j,
                float(abs(b - score).max()),
                int((b.argmax(1) != score.argmax(1)).sum()),
                flush=True,
            )
            assert np.array_equal(b.argmax(1), score.argmax(1))
    np.savez_compressed(dest, index=np.where(va)[0], pred=score.argmax(1) + 1)
    print(job, len(score), int((score.argmax(1) != y[va]).sum()), flush=True)


def prep(k):
    p = DATA / f"reps_{k}.npz"
    if not p.exists():
        r, t = variants(k)
        tmp = p.with_name(p.stem + "_" + str(__import__("os").getpid()) + ".npz")
        np.savez(tmp, rot=r, pitch=t)
        tmp.replace(p)


def collect(tasks):
    s = pd.read_csv(ROOT / "inputs/p4_seeds.csv")
    loo = pd.read_csv(ROOT / "inputs/raw3_loso_p4.csv")
    train = pd.read_csv(DATA / "raw3_train.csv")
    for a in [s, loo]:
        for k in ["row", "subject", "y"]:
            assert np.array_equal(a[k], train[k])
    for kind, j, original in tasks:
        name = "Fixed" if original else "Spectrum"
        frame, k = (loo, name) if kind == "person" else (s, f"{name}_{410 + j // 10}")
        z = np.load(DATA / f"repeat_{kind}_{j}{suffix(original)}.npz")
        frame.loc[z["index"], k] = z["pred"]
    assert not loo.isna().any().any() and not s.isna().any().any()
    s.astype(int).to_csv(RES / "seeds.csv", index=False)
    loo.astype(int).to_csv(RES / "loso.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--original", action="store_true")
    args = parser.parse_args()
    jobs = [("fold", j) for j in FOLDS] + [("person", int(g)) for g in np.unique(arrays("raw3")[2])]
    extra = [("fold", 10 * k + j) for k in range(1, 5) for j in FOLDS]
    all_jobs = [(*q, k) for q in jobs + extra for k in (False, True)]
    jobs = [(*q, args.original) for q in jobs]
    extra = [(*q, args.original) for q in extra]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(fit, jobs))
        list(pool.map(prep, range(1, 5)))
        list(pool.map(fit, extra))
    if all((DATA / f"repeat_{a}_{j}{suffix(k)}.npz").exists() for a, j, k in all_jobs):
        collect(all_jobs)
