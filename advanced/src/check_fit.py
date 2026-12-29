"""Inspect a new fit without changing it. Match upstream rows even when not joinable."""

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def upstream_svm(work, upstream):
    data = work / "cache"
    lineage = pd.read_csv(R / "evidence/lineage.csv.gz")
    refs = {}
    for name, phase in (("train", "cv"), ("test", "review")):
        x = np.load(data / f"uci_{name}.npy", allow_pickle=False)
        m = pd.read_csv(data / f"uci_{name}.csv")
        ref = lineage[lineage.split == phase].reset_index(drop=True)
        assert x.shape == (len(ref), 561)
        pd.testing.assert_frame_equal(m, ref[m.columns])
        if upstream:
            raw = upstream / "data/raw" / name
            np.testing.assert_array_equal(x, np.loadtxt(raw / f"X_{name}.txt"))
            for col in ("y", "subject"):
                np.testing.assert_array_equal(ref[col], np.loadtxt(raw / f"{col}_{name}.txt"))
        refs[name] = (x, ref)
    if upstream:
        analysis = upstream / "analysis/results"
        pd.testing.assert_frame_equal(
            pd.read_csv(analysis / "subject_folds.csv"),
            pd.read_csv(work / "inputs/subject_folds.csv"),
        )
        p = pd.read_csv(analysis / "predictions.csv").rename(
            columns={"test_row": "row", "true": "y"}
        )
        cols = ["row", "subject", "y", "SVM", "wrong_models"]
        pd.testing.assert_frame_equal(p[cols], refs["test"][1][cols])
        votes = p[["SVM", "logistic_regression", "LightGBM", "random_forest", "KNN"]]
        np.testing.assert_array_equal(votes.ne(p.y, axis=0).sum(1), p.wrong_models)
        print("Repository: all feature values, people, targets, folds and five-way error counts OK")
    x, train = refs["train"]
    folds = pd.read_csv(work / "inputs/subject_folds.csv").set_index("subject").fold
    np.testing.assert_array_equal(train.subject.map(folds), train.fold)
    for name, (test, m) in refs.items():
        pred = np.zeros(len(m), dtype=int)
        for k in sorted(set(m.fold)):
            fit = train.fold != k
            target = m.fold == k
            assert not set(train.subject[fit]) & set(m.subject[target])
            estimator = make_pipeline(
                StandardScaler(), SVC(C=100, kernel="linear", random_state=42)
            )
            estimator.fit(x[fit], train.y[fit])
            pred[target] = estimator.predict(test[target])
        np.testing.assert_array_equal(pred, m.SVM)
        print(f"Official SVM {name}: {len(pred)} matches, {(pred != m.y).sum()} errors")


def array_check(a, b):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        assert set(x.files) == set(y.files)
        for k in x.files:
            if x[k].dtype.kind == "f":
                np.testing.assert_allclose(x[k], y[k], atol=2e-8, rtol=1e-6, err_msg=str(a))
            else:
                np.testing.assert_array_equal(x[k], y[k], err_msg=str(a))


def config(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            config(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-5)


def compare(work, only):
    fitted = work / "results"
    dirs = ["calibration"]
    sources = sorted((R / "scores").glob("*.npz"))
    assert len(sources) == 32
    for path in sources:
        array_check(path, work / "scores" / path.name)
    params = "calibration/parameters.json"
    config(json.loads((R / params).read_text()), json.loads((fitted / params).read_text()))
    print("32 fit score archives and calibration parameters OK")
    if not only:
        dirs += ["matched", "mechanism", "factorial", "stress", "transfer", "noise"]
        array_check(R / "stress/scores.npz", fitted / "stress/scores.npz")
        name = "cost/predictions.csv"
        pd.testing.assert_frame_equal(pd.read_csv(R / name), pd.read_csv(fitted / name))
        print("Perturbation score archive and cost model predictions OK. Timings and RSS vary.")
    for directory in dirs:
        files = list((R / directory).glob("*.csv*"))
        assert files
        for path in files:
            fresh = fitted / directory / path.name
            pd.testing.assert_frame_equal(
                pd.read_csv(path),
                pd.read_csv(fresh),
                check_dtype=False,
                atol=2e-8,
                rtol=1e-6,
                obj=directory + "/" + path.name,
            )
        print(directory, len(files), "tables OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--models-only", action="store_true")
    a = p.parse_args()
    upstream_svm(a.work, a.upstream)
    compare(a.work, a.models_only)
