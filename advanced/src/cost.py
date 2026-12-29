"""Paired, interleaved CPU benchmark for single raw3 windows and 32-window batches.

Build first. Run as a separate process, after compute-intensive training.
Only the locally fitted objects cross the private multiprocessing pipe.
"""

import os

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import pickle
import platform
import subprocess
import sys
from time import perf_counter_ns, process_time_ns
from importlib.metadata import version
import zlib

import numpy as np
import pandas as pd
import psutil
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_info, threadpool_limits

from features import extract
from serve7 import Predictor, vector

SEED = 231741
NAMES = ("LR", "SVM", "LGB", "FlexRBF", "Flex_Far")
MIB = 1024**2


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fit_models(cache, folder, y):
    x, fx = [
        np.load(cache / ("raw3_train" + suffix + ".npy"), allow_pickle=False)
        for suffix in ("", "_flex")
    ]
    require(x.shape == fx.shape == (6191, 561), "raw3 training shape")
    models = {}
    for k, estimator, features in (
        ("LR", LogisticRegression(C=3.5, solver="lbfgs", max_iter=1000), x),
        ("SVM", SVC(kernel="linear", C=100, random_state=42), x),
        ("FlexRBF", SVC(kernel="rbf", C=5, gamma="scale"), fx),
    ):
        models[k] = make_pipeline(StandardScaler(), estimator).fit(features, y - 1)
    models["LGB"] = (
        LGBMClassifier(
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
        .fit(x, y - 1)
        .booster_
    )
    models["Flex_Far"] = Predictor("raw3", folder)
    return models


def featurize(name, w):
    return vector(w) if name.startswith("Flex") else extract(w)[0]


def infer(name, model, x):
    if name == "Flex_Far":
        return model.predict(x)
    if name == "LGB":
        return model.predict(x, num_threads=1).argmax(1) + 1
    return model.predict(x) + 1


def resident_worker(pipe, name, windows):
    """Measure RSS after common imports and copy of identical raw windows."""
    with threadpool_limits(limits=1):
        p = psutil.Process()
        gc.collect()
        rss0 = p.memory_info().rss
        model = pipe.recv()
        gc.collect()
        rss1 = p.memory_info().rss
        pred = infer(name, model, featurize(name, windows))
        gc.collect()
        rss2 = p.memory_info().rss
        pipe.send((rss0, rss1, rss2, pred))
        pipe.close()


def resident(name, model, windows, expected):
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    proc = ctx.Process(target=resident_worker, args=(b, name, windows))
    proc.start()
    b.close()
    a.send(model)
    rss0, rss1, rss2, pred = a.recv()
    a.close()
    proc.join()
    require(proc.exitcode == 0 and np.array_equal(pred, expected), f"{name} reload")
    # Use the same container and compression level for all fitted states.
    blob = pickle.dumps(model, protocol=5)
    return dict(
        model=name,
        bytes=len(zlib.compress(blob, 6)),
        uncompressed_bytes=len(blob),
        baseline_rss=rss0,
        loaded_rss=rss1,
        warm_rss=rss2,
    )


def reference(w, cache, models, meta):
    """Measure accuracy on the entire review set. Verify both feature caches."""
    ref = meta[["row", "subject", "y"]].copy()
    for feature_kind, suffix in [("LR", ""), ("Flex_Far", "_flex")]:
        z = np.vstack([featurize(feature_kind, w[i : i + 128]) for i in range(0, len(w), 128)])
        saved = np.load(cache / f"raw3_test{suffix}.npy", allow_pickle=False)
        require(
            z.shape == (2502, 561) and np.allclose(z, saved, atol=1e-8, rtol=1e-8),
            f"{feature_kind} feature replay",
        )
        for k in NAMES:
            if k.startswith("Flex") == bool(suffix):
                ref[k] = np.concatenate(
                    [infer(k, models[k], z[i : i + 128]) for i in range(0, len(w), 128)]
                )
    return ref


def draws(ref, rng):
    balanced = []
    for _, d in ref.groupby(["subject", "y"]):
        balanced.extend(rng.choice(d.index.to_numpy(), size=2, replace=False))
    require(len(balanced) == len(set(balanced)) == 108, "review timing strata")
    return np.asarray(balanced)


def measure(models, w, ref, smoke):
    rng = np.random.default_rng(SEED)
    positions = draws(ref, rng)
    expected = {k: ref[k].to_numpy() for k in NAMES}
    for k in NAMES:
        for i in rng.permutation(positions)[:12]:
            z = infer(k, models[k], featurize(k, w[i : i + 1]))
            require(z[0] == expected[k][i], f"{k} warm-up")
        infer(k, models[k], featurize(k, w[positions[:32]]))
    records = []
    # Timings exclude random draws, slicing, validation and file reads.
    for rep in range(1 if smoke else 3):
        plans = [[i] for i in rng.permutation(positions)[: 4 if smoke else len(positions)]]
        plans += [rng.choice(len(ref), 32, replace=False) for _ in range(1 if smoke else 8)]
        for trial in rng.permutation(len(plans)):
            ids = np.asarray(plans[trial], dtype=int)
            raw, rows = w[ids], " ".join(str(i + 1) for i in ids)
            for order, j in enumerate(rng.permutation(len(NAMES))):
                k = NAMES[j]
                model = models[k]
                cpu = process_time_ns()
                start = perf_counter_ns()
                x = featurize(k, raw)
                mid = perf_counter_ns()
                z = infer(k, model, x)
                end = perf_counter_ns()
                cpu = process_time_ns() - cpu
                require(np.array_equal(z, expected[k][ids]), f"{k} single/batch disagreement")
                records.append(
                    dict(
                        model=k,
                        repeat=rep + 1,
                        trial=trial + 1,
                        order=order + 1,
                        batch=len(raw),
                        rows=rows,
                        outputs=" ".join(map(str, z)),
                        feature_ns=mid - start,
                        predict_ns=end - mid,
                        total_ns=end - start,
                        cpu_ns=cpu,
                    )
                )
        print("timed round", rep + 1, "records so far", len(records), flush=True)
    return pd.DataFrame(records)


def summarize(ref, times, memory, smoke):
    nt = 4 if smoke else 108
    nb = 1 if smoke else 8
    nr = 1 if smoke else 3
    require(len(ref) == 2502 and ref.subject.nunique() == 9, "review size")
    require(set(times.model) == set(memory.model) == set(NAMES), "candidate mismatch")
    require((times.total_ns == times.feature_ns + times.predict_ns).all(), "latency arithmetic")
    require(
        (times[["total_ns", "feature_ns", "predict_ns", "cpu_ns"]] > 0).all().all(),
        "non-positive duration",
    )
    require(set(times.batch) == {1, 32} and len(memory) == len(NAMES), "measurement shape")
    for r in times.itertuples():
        inds = np.asarray([int(i) - 1 for i in str(r.rows).split()])
        require(
            len(set(inds)) == len(inds) == r.batch and inds.min() >= 0 and inds.max() < len(ref),
            "invalid raw window IDs",
        )
        require(
            " ".join(map(str, ref[r.model].to_numpy()[inds])) == str(r.outputs),
            "per-trial prediction mismatch",
        )
    for _, g in times.groupby(["repeat", "trial"]):
        require(
            len(g) == len(NAMES)
            and g.rows.nunique() == 1
            and set(g.order) == set(range(1, 6))
            and set(g.model) == set(NAMES),
            "pairing",
        )
    ans = []
    for k in NAMES:
        t = times[times.model == k]
        single, batch = t[t.batch == 1], t[t.batch == 32]
        require((len(single), len(batch)) == (nt * nr, nb * nr), f"{k} trials")
        if not smoke:
            for j in range(1, 4):
                idx = single.loc[single.repeat == j, "rows"].astype(int) - 1
                require(
                    len(set(idx)) == nt
                    and ref.iloc[idx].groupby(["subject", "y"]).size().eq(2).all(),
                    "balanced per-participant trials",
                )
        m = memory[memory.model == k].iloc[0]
        errors = int((ref.y != ref[k]).sum())
        result = dict(
            model=k,
            n=len(ref),
            errors=errors,
            acc=1 - errors / len(ref),
            bytes=int(m.bytes),
            rss_mib=(int(m.loaded_rss) - int(m.baseline_rss)) / MIB,
            warm_rss_mib=(int(m.warm_rss) - int(m.baseline_rss)) / MIB,
        )
        for f in ["feature", "predict", "total", "cpu"]:
            for p in (50, 95):
                result[f"{f}_p{p}_ms"] = np.percentile(single[f"{f}_ns"], p) / 1e6
        for rep, g in single.groupby("repeat"):
            result[f"round{rep}_p50_ms"] = np.median(g.total_ns) / 1e6
        result["batch32_per_s"] = 32 * len(batch) * 1e9 / batch.total_ns.sum()
        ans.append(result)
    for i in ans:
        i["pareto"] = not any(
            j["errors"] <= i["errors"]
            and j["total_p50_ms"] <= i["total_p50_ms"]
            and (j["errors"] < i["errors"] or j["total_p50_ms"] < i["total_p50_ms"])
            for j in ans
        )
    return pd.DataFrame(ans)


def host():
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return dict(
        cpu=cpu,
        os=platform.platform(),
        python=platform.python_version(),
        arch=platform.machine(),
        logical_cpus=os.cpu_count(),
        ram_bytes=psutil.virtual_memory().total,
        seed=SEED,
        packages={
            k: version(k)
            for k in [
                "numpy",
                "scipy",
                "psutil",
                "pandas",
                "scikit-learn",
                "lightgbm",
                "threadpoolctl",
            ]
        },
        threads=[{k: v for k, v in d.items() if k != "filepath"} for d in threadpool_info()],
        serialization="zlib 6, pickle protocol 5, inference state only",
        clock="perf_counter_ns, process_time_ns",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--smoke", action="store_true", help="Short run, not a final benchmark")
    group.add_argument("--replay", action="store_true", help="Verify summary from recorded trials")
    a = p.parse_args()
    out = a.out
    if a.replay:
        data = json.loads((out / "environment.json").read_text(encoding="utf8"))
        summary = summarize(
            *[pd.read_csv(out / f"{f}.csv") for f in ("predictions", "timings", "memory")],
            data["smoke"],
        )
        pd.testing.assert_frame_equal(
            summary, pd.read_csv(out / "summary.csv"), check_exact=False, rtol=1e-10, atol=1e-10
        )
        print("Replayed five-model cost summary.")
        return
    if not a.work:
        p.error("--work needed for new measurements")
    if (out / "environment.json").exists():
        p.error("Existing measurement, use --replay or a new --out")
    out.mkdir(exist_ok=True, parents=True)
    cache, folder = a.work / "cache", a.work / "models" / "0"
    train, test = [pd.read_csv(cache / f"raw3_{s}.csv") for s in ("train", "test")]
    require(
        train.subject.nunique() == 21
        and test.subject.nunique() == 9
        and set(train.subject).isdisjoint(test.subject)
        and np.array_equal(test.row.to_numpy(), np.arange(1, 2503)),
        "review set membership",
    )
    w = np.load(cache / "windows_test.npy", allow_pickle=False)
    require(w.shape == (2502, 150, 6), "three-second windows")
    with threadpool_limits(limits=1):
        env = host()
        env.update(smoke=a.smoke, window_sha256=hashlib.sha256(w.tobytes()).hexdigest())
        require(all(t["num_threads"] == 1 for t in env["threads"]), "thread pool not limited")
        models = fit_models(cache, folder, train.y.to_numpy())
        ref = reference(w, cache, models, test)
        print("historical errors", {k: int((ref[k] != ref.y).sum()) for k in NAMES}, flush=True)
        memory = pd.DataFrame(
            [resident(k, models[k], w[:32], ref[k].to_numpy()[:32]) for k in NAMES]
        )
        env["weights_sha256"] = {}
        for t in ("gait", "static"):
            with (folder / f"raw3_{t}.npz").open("rb") as fp:
                env["weights_sha256"][t] = hashlib.file_digest(fp, "sha256").hexdigest()
        print("starting interleaved measurement", flush=True)
        env["start_utc"] = datetime.now(timezone.utc).isoformat()
        psutil.cpu_percent(None)
        times = measure(models, w, ref, a.smoke)
        env["logical_cpu_busy_pct"] = psutil.cpu_percent(None)
        env["end_utc"] = datetime.now(timezone.utc).isoformat()
        env["model_npz_bytes"] = sum(
            (folder / f"raw3_{t}.npz").stat().st_size for t in ("gait", "static")
        )
    summary = summarize(ref, times, memory, a.smoke)
    for table, name in [
        (ref, "predictions"),
        (times, "timings"),
        (memory, "memory"),
        (summary, "summary"),
    ]:
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "environment.json").write_text(
        json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
