"""Exploratory paired attribution after the joint-noise result. No model fitting."""

# isort: skip_file
# Load stress first to apply its process-wide BLAS limits before NumPy.
import argparse
import gzip
from pathlib import Path

from stress import FOLDS, META, data, perturb, predictor, require, scenarios, scores

import numpy as np
import pandas as pd

CONDITIONS = ("clean", "acc_only", "gyro_only", "joint")
CASES = tuple(c for c in scenarios() if c[1] == "noise10")


def run(work, stress, out):
    from serve7 import vector

    meta, w, _ = data(work)
    source = pd.read_csv(stress / "windows.csv.gz")
    pd.testing.assert_frame_equal(source[META], meta)
    frame = meta.copy()
    for case in CASES:
        name, _, _, _, seed = case
        noisy = perturb(w, case)
        frame[f"clean_{seed}"] = source.clean_Flex_Far
        frame[f"joint_{seed}"] = source[name + "_Flex_Far"]
        for label, active, untouched in (
            ("acc_only", slice(0, 3), slice(3, 6)),
            ("gyro_only", slice(3, 6), slice(0, 3)),
        ):
            a = w.copy()
            a[:, :, active] = noisy[:, :, active]
            require(
                np.array_equal(a[:, :, untouched], w[:, :, untouched]),
                "modified controls",
            )
            x = np.vstack([vector(a[i : i + 192]) for i in range(0, len(a), 192)])
            h = np.zeros(len(w), dtype=int)
            for k in FOLDS:
                v = np.flatnonzero(meta.fold.to_numpy() == k)
                model = predictor(work, k)
                for j in range(0, len(v), 192):
                    i = v[j : j + 192]
                    h[i] = model.predict(x[i])
            frame[f"{label}_{seed}"] = h
            print(label, seed, "errors", int((h != meta.y).sum()), flush=True)
    out.mkdir(exist_ok=True, parents=True)
    with gzip.GzipFile(filename=str(out / "windows.csv.gz"), mode="xb", mtime=0) as fp:
        fp.write(frame.to_csv(index=False, lineterminator="\n").encode())
    for name, table in tables(frame).items():
        table.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")


def tables(frame):
    rows = []
    panel = {}
    y = frame.y.to_numpy()
    groups = list(frame.groupby("subject", sort=True).indices.values())
    for label in CONDITIONS:
        arr = []
        for case in CASES:
            seed = case[-1]
            h = frame[f"{label}_{seed}"].to_numpy()
            require(np.isin(h, range(1, 7)).all(), "invalid prediction")
            f = np.array([scores(y[i], h[i])["macro_f1"] for i in groups])
            rows.append(
                dict(
                    condition=label,
                    seed=seed,
                    person_f1=f.mean(),
                    sit_to_stand=int(((y == 4) & (h == 5)).sum()),
                    stand_to_sit=int(((y == 5) & (h == 4)).sum()),
                    **scores(y, h),
                )
            )
            arr.append(f)
        panel[label] = np.mean(arr, axis=0)
    clean, acc, gyro, both = (panel[k] for k in CONDITIONS)
    pairs = []
    indices = np.random.default_rng(82307).integers(21, size=(20000, 21))
    for name, d in [
        ("acc_only-clean", acc - clean),
        ("gyro_only-clean", gyro - clean),
        ("joint-clean", both - clean),
        ("gyro_only-acc_only", gyro - acc),
        ("interaction", both - gyro - acc + clean),
    ]:
        lo, hi = np.quantile(d[indices].mean(1), [0.025, 0.975])
        pairs.append(
            {
                "comparison": name,
                "delta_pp": d.mean() * 100,
                "low_pp": lo * 100,
                "high_pp": hi * 100,
                "improved": (d > 1e-12).sum(),
                "worse": (d < -1e-12).sum(),
            }
        )
    detail = pd.DataFrame(rows)
    summary = detail.drop(columns="seed").groupby("condition", as_index=False, sort=False).mean()
    return {"summary": summary, "paired": pd.DataFrame(pairs), "seeds": detail}


def replay(stress, out):
    frame = pd.read_csv(out / "windows.csv.gz")
    source = pd.read_csv(stress / "windows.csv.gz")
    pd.testing.assert_frame_equal(source[META], frame[META])
    for name, _, _, _, seed in CASES:
        np.testing.assert_array_equal(frame[f"clean_{seed}"], source.clean_Flex_Far)
        np.testing.assert_array_equal(frame[f"joint_{seed}"], source[name + "_Flex_Far"])
    for name, table in tables(frame).items():
        pd.testing.assert_frame_equal(
            pd.read_csv(out / (name + ".csv")),
            table,
            check_dtype=False,
            atol=2e-10,
            rtol=2e-10,
        )
    print("Sensor decomposition checked", len(frame), "rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--stress", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay", action="store_true")
    a = p.parse_args()
    if not a.replay:
        if a.work is None:
            p.error("--work required when computing")
        run(a.work, a.stress, a.out)
    replay(a.stress, a.out)
