"""Paired trial at the signal level. Protocol and limitations in docs/STRESS_PLAN.md."""

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

PLAN = "6ecfb008d55f4a117057a272aaedf7743cecc6c7ca87db220200e7bebd226654"
AXES = ("aX", "aY", "aZ", "gX", "gY", "gZ")
META = ["row", "subject", "fold", "y"]
MODELS = ("LGB", "Flex_Far", "SpareLR")
FOLDS = tuple(range(1, 6))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def scenarios():
    """Name, group (average factors within person), transform, magnitude, index or seed."""
    yield "clean", "clean", "clean", 0, 0
    for j, a in enumerate("XYZ"):
        for s in (-1, 1):
            yield f"rot_{a}{s * 30:+d}", "rot30", "rotate", s * 30, j
    for level in (2, 10, 50):
        for seed in (1801, 1802):
            yield f"noise{level}_{seed}", f"noise{level}", "noise", level, seed
    for level in (2, 8):
        for seed in (2801, 2802):
            yield f"jitter{level}_{seed}", f"jitter{level}", "jitter", level, seed
    for k in (5, 25):
        for method in ("hold", "linear"):
            name = f"{method}{k}"
            yield name, name, method, k, 3801
    for j, axis in enumerate(AXES):
        yield f"dead_{axis}", "dead", "dead", 0, j


def dead_axis(w):
    """0 = none, 1..6 = single dead axis, -1 = multiple. Idealized all-zero failure."""
    z = (w == 0).all(1)
    return np.where(z.sum(1) > 1, -1, np.where(z.any(1), z.argmax(1) + 1, 0))


def perturb(w, case):
    _, _, kind, level, seed = case
    n = len(w)
    if kind == "clean":
        return w
    if kind == "rotate":
        from scipy.spatial.transform import Rotation

        R = Rotation.from_euler("XYZ"[seed], level, degrees=True).as_matrix()
        u = w.reshape(n, 300, 3)
        z = u @ R.T
        require(
            np.allclose(
                np.linalg.norm(u, axis=2),
                np.linalg.norm(z, axis=2),
                atol=1e-12,
                rtol=1e-12,
            ),
            "rotation magnitude",
        )
        return z.reshape(w.shape)
    rng = np.random.default_rng(seed)
    if kind == "noise":
        return w + rng.normal(size=w.shape) * (level / 1000) * np.array([1, 1, 1, 2, 2, 2])
    i = np.arange(n)[:, None]
    if kind == "jitter":
        # Shift timestamp in sample units (20 ms) and linearly resample all channels.
        t = rng.uniform(-level / 20, level / 20, size=(n, 150))
        t[:, [0, -1]] = 0
        t += np.arange(150)
        require((np.diff(t, axis=1) > 0).all(), "non-monotone time")
        j = np.minimum(t.astype(int), 148)
        p = (t - j)[:, :, None]
        return (1 - p) * w[i, j] + p * w[i, j + 1]
    z = w.copy()
    if kind == "dead":
        z[:, :, seed] = 0
    elif kind in ("hold", "linear"):
        start = rng.integers(13, 137, size=(n, 1)) - level // 2
        # Missing values themselves are never read. A hold uses only the left endpoint.
        x = w[i, start - 1]
        if kind == "linear":
            x = x + (w[i, start + level] - x) * (np.arange(1, level + 1)[:, None] / (level + 1))
        z[i, start + np.arange(level)] = x
    else:
        raise ValueError(kind)
    return z


def two_views(w):
    """Exactly one extraction of shared features. Neither model sees the other's row."""
    from delta import delta
    from features import extract
    from micro import encode as micro
    from serve7 import extra, pack
    from spectrum import encode as spectral

    x = extract(w)[0]
    z = micro(spectral(x, w)[0], w, delta)[0]
    return x, pack(z, extra(w))


def data(work):
    cache = work / "cache"
    table = pd.read_csv(cache / "raw3_train.csv")
    folds = pd.read_csv(work / "inputs/subject_folds.csv").set_index("subject").fold
    table["fold"] = table.subject.map(folds).astype(int)
    meta = table[META].copy()
    validate(meta)
    return (
        meta,
        np.load(cache / "windows_train.npy", mmap_mode="r"),
        np.load(cache / "raw3_train.npy", mmap_mode="r"),
    )


def validate(m):
    require(len(m) == 6191 and np.array_equal(m.row, np.arange(1, 6192)), "window IDs")
    require(m.subject.nunique() == 21 and set(m.fold) == set(FOLDS), "21 people, 5 folds")
    require(m.groupby("subject").fold.nunique().max() == 1, "overlapping subjects")
    require(
        set(m.y) == set(range(1, 7)) and m.groupby("subject").y.nunique().min() == 6,
        "missing activity",
    )


def baseline(work):
    from lightgbm import LGBMClassifier

    meta, _, x = data(work)
    f, y = meta.fold.to_numpy(), meta.y.to_numpy() - 1
    models = {}
    for k in FOLDS:
        m = LGBMClassifier(
            objective="multiclass",
            n_estimators=400,
            learning_rate=0.1,
            num_leaves=7,
            min_child_samples=40,
            colsample_bytree=0.6,
            reg_lambda=1,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
        )
        m.fit(x[f != k], y[f != k])
        models[k] = m.booster_.model_to_string()
    return models


@lru_cache(maxsize=5)
def predictor(work, k):
    from serve7 import Predictor

    return Predictor("raw3", work / "models" / str(k))


def init(work, lgb):
    from lightgbm import Booster

    global STORE
    STORE = work, data(work), {k: Booster(model_str=v) for k, v in lgb.items()}


def one(case):
    from serve7 import vector
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    t = perf_counter()
    work, (meta, clean, raw), lgb = STORE
    name, _, kind, _, seed = case
    w = perturb(clean, case)
    n = len(w)
    f, y = meta.fold.to_numpy(), meta.y.to_numpy()
    flag = dead_axis(w)
    require(np.all(flag == (seed + 1 if kind == "dead" else 0)), name + " detector")
    x, z = np.empty((n, 561)), np.empty((n, 561))
    for j in range(0, n, 192):
        v = slice(j, j + 192)
        x[v], z[v] = two_views(w[v])
    require(np.isfinite(x).all() and np.isfinite(z).all(), "nonfinite features " + name)
    if kind == "clean":
        require(np.array_equal(raw, x), "baseline features mismatch")
    # Independently exercise the production API on all clean rows and every intervention.
    chunks = range(0, n, 192) if kind == "clean" else (0, n - 192)
    for j in chunks:
        v = slice(j, j + 192)
        require(np.array_equal(z[v], vector(w[v])), "inference feature drift " + name)
    scores = np.zeros((n, 6))
    h = {model: np.zeros(n, dtype=np.uint8) for model in MODELS[:2]}
    if kind == "dead":
        h["SpareLR"] = np.zeros(n, dtype=np.uint8)
    for k in FOLDS:
        va = np.flatnonzero(f == k)
        h["LGB"][va] = 1 + lgb[k].predict(x[va], num_threads=1).argmax(1)
        clf = predictor(work, k)
        for j in range(0, len(va), 192):
            s = va[j : j + 192]
            scores[s] = clf.scores(z[s])
            h["Flex_Far"][s] = scores[s].argmax(1) + 1
        if kind == "dead":
            # Dispatch to the LR fitted for the detected dead axis, never infer a true label.
            require((flag[va] == seed + 1).all(), "unexpected replacement")
            m = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=3.5, max_iter=1000, solver="lbfgs"),
            )
            m.fit(x[f != k], y[f != k] - 1)
            h["SpareLR"][va] = 1 + m.predict(x[va])
    require(all(np.isin(a, np.arange(1, 7)).all() for a in h.values()), "incomplete")
    print(
        name,
        {k: int((a != y).sum()) for k, a in h.items()},
        round(perf_counter() - t, 2),
        "s",
        flush=True,
    )
    return name, flag, h, scores


def simulate(work, out, jobs):
    import importlib.metadata

    start = perf_counter()
    meta = data(work)[0]
    out.mkdir(parents=True, exist_ok=True)
    for f in ("windows.csv.gz", "audit.json", "summary.csv", "scores.npz"):
        require(not (out / f).exists(), "Use a fresh output directory")
    models = baseline(work)
    print("5 LightGBM models ready", round(perf_counter() - start, 1), "s", flush=True)
    rows = {}
    all_scores = {}
    with ProcessPoolExecutor(
        max_workers=jobs,
        mp_context=mp.get_context("spawn"),
        initializer=init,
        initargs=(work, models),
    ) as pool:
        for name, flag, pred, val in pool.map(one, scenarios()):
            all_scores[name] = val
            rows[name + "_alarm"] = flag
            for model, value in pred.items():
                rows[name + "_" + model] = value
    np.savez_compressed(out / "scores.npz", **all_scores)
    frame = pd.concat([meta, pd.DataFrame(rows)], axis=1)
    with gzip.GzipFile(filename=str(out / "windows.csv.gz"), mode="wb", mtime=0) as fp:
        fp.write(frame.to_csv(index=False, lineterminator="\n").encode())
    records = summarize(frame)
    for k, data_frame in records.items():
        data_frame.to_csv(out / (k + ".csv"), index=False, float_format="%.12g")
    info = {
        "track": "raw3",
        "split": "cv",
        "plan_sha256": PLAN,
        "n": len(meta),
        "people": meta.subject.nunique(),
        "scenarios": len(list(scenarios())),
        "baseline_clean_feature_matches": len(meta),
        "flex_clean_feature_matches": len(meta),
        "flex_feature_checks_per_perturbation": 384,
        "clean_false_alarm": int((frame.clean_alarm != 0).sum()),
        "dead_axis_true_alarms": int(
            (frame[[k[0] + "_alarm" for k in scenarios() if k[2] == "dead"]] != 0).values.sum()
        ),
        "clean_errors": {j: int((frame["clean_" + j] != frame.y).sum()) for j in MODELS[:2]},
        "versions": {
            j: importlib.metadata.version(j)
            for j in ("numpy", "scipy", "scikit-learn", "lightgbm", "pandas")
        },
        "resample_seed": 82307,
        "person_draws": 20000,
        "predictions_sha256": hashlib.sha256((out / "windows.csv.gz").read_bytes()).hexdigest(),
    }
    (out / "audit.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


def scores(y, h):
    cm = np.bincount((y - 1) * 6 + h - 1, minlength=36).reshape(6, 6)
    f1 = 2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))
    count = len(y)
    errors = int((y != h).sum())
    ss = int(cm[3, 4] + cm[4, 3])
    dyn = int(cm[:3, :3].sum() - np.trace(cm[:3, :3]))
    return {
        "n": count,
        "errors": errors,
        "acc": 1 - errors / count,
        "macro_f1": f1.mean(),
        "sitstand": ss,
        "dynamic": dyn,
        "other": errors - ss - dyn,
    }


def summarize(frame):
    """Reconstruct every estimate from the included predictions and group labels."""
    validate(frame)
    cases = list(scenarios())
    people = []
    summary = []
    groups = {}
    by_subject = list(frame.groupby("subject", sort=True).indices.items())
    draws = np.random.default_rng(82307).integers(21, size=(20000, 21))
    y = frame.y.to_numpy(dtype=int)
    for name, group, kind, level, seed in cases:
        cols = MODELS if kind == "dead" else MODELS[:2]
        expected = seed + 1 if kind == "dead" else 0
        require((frame[name + "_alarm"] == expected).all(), name + " detector replay")
        for model in cols:
            h = frame[name + "_" + model].to_numpy(dtype=int)
            require(np.isin(h, np.arange(1, 7)).all(), name + " invalid prediction")
            per_person = []
            for sid, ix in by_subject:
                value = scores(y[ix], h[ix])
                people.append(
                    dict(
                        scenario=name,
                        group=group,
                        model=model,
                        subject=sid,
                        fold=frame.fold.iloc[ix[0]],
                        **value,
                    )
                )
                per_person.append(value["macro_f1"])
            groups.setdefault((group, model), []).append(per_person)
            summary.append(
                dict(
                    scenario=name,
                    group=group,
                    model=model,
                    kind=kind,
                    level=level,
                    index=seed,
                    person_f1=np.mean(per_person),
                    worst_f1=min(per_person),
                    **scores(y, h),
                )
            )
    agg = {k: np.mean(v, axis=0) for k, v in groups.items()}

    def compare(vec):
        lo, hi = np.quantile(vec[draws].mean(1), [0.025, 0.975])
        return {
            "delta_pp": 100 * vec.mean(),
            "low_pp": 100 * lo,
            "high_pp": 100 * hi,
            "improved": int((vec > 1e-12).sum()),
            "worse": int((vec < -1e-12).sum()),
        }

    pairs = []
    panel = []
    df = pd.DataFrame(summary)
    for (group, model), res in agg.items():
        subset = df[(df.group == group) & (df.model == model)]
        panel.append(
            {
                "group": group,
                "model": model,
                "repeats": len(subset),
                "people": len(res),
                "n_per_repeat": len(y),
                "acc": subset.acc.mean(),
                "person_f1": res.mean(),
                "worst_f1": min(res),
                "mean_errors": subset.errors.mean(),
                "mean_sitstand": subset.sitstand.mean(),
                "mean_dynamic": subset.dynamic.mean(),
                "mean_other": subset.other.mean(),
            }
        )
        if group != "clean" and model != "SpareLR":
            pairs.append(
                dict(
                    group=group,
                    comparison=model + "-own_clean",
                    **compare(res - agg[("clean", model)]),
                )
            )
        if model == "Flex_Far":
            d = res - agg[(group, "LGB")]
            pairs.append(dict(group=group, comparison="Flex_Far-LGB", **compare(d)))
            if group != "clean":
                dd = d - (agg[("clean", model)] - agg[("clean", "LGB")])
                pairs.append(
                    dict(
                        group=group,
                        comparison="change_Flex_Far-change_LGB",
                        **compare(dd),
                    )
                )
        if group.startswith("linear"):
            base = group.replace("linear", "hold")
            pairs.append(
                dict(
                    group=group,
                    comparison=model + "_linear-hold",
                    **compare(res - agg[(base, model)]),
                )
            )
        if model == "SpareLR":
            for m in MODELS[:2]:
                pairs.append(
                    dict(
                        group=group,
                        comparison="SpareLR-" + m,
                        **compare(res - agg[(group, m)]),
                    )
                )
    return {
        "summary": pd.DataFrame(panel),
        "paired": pd.DataFrame(pairs),
        "scenarios": df,
        "people": pd.DataFrame(people),
    }


def replay(out):
    audit = json.loads((out / "audit.json").read_text(encoding="utf8"))
    path = out / "windows.csv.gz"
    require(
        hashlib.sha256(path.read_bytes()).hexdigest() == audit["predictions_sha256"],
        "raw predictions fingerprint",
    )
    require(audit["plan_sha256"] == PLAN, "stress plan")
    archive = pd.read_csv(path)
    clean = {j: int((archive["clean_" + j] != archive.y).sum()) for j in MODELS[:2]}
    require(clean == audit["clean_errors"], "clean count")
    for key, built in summarize(archive).items():
        ref = pd.read_csv(out / (key + ".csv"))
        pd.testing.assert_frame_equal(ref, built, check_dtype=False, rtol=2e-10, atol=2e-10)
    print(
        "Stress replay OK",
        len(archive),
        "windows,",
        len(list(scenarios())),
        "paired scenarios, clean errors",
        clean,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, help="Training workspace containing five CV models")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    p.add_argument("--replay", action="store_true", help="Recompute tables from windows.csv.gz")
    a = p.parse_args()
    doc = Path(__file__).resolve().parents[1] / "docs" / "STRESS_PLAN.md"
    if doc.exists():
        require(
            hashlib.sha256(doc.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == PLAN,
            "unexpected study plan",
        )
    if not a.replay:
        if not a.work:
            p.error("--work required to generate results")
        simulate(a.work.resolve(), a.out, a.jobs)
    replay(a.out)


if __name__ == "__main__":
    main()
