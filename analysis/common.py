"""Data contract, output paths and the fixed baseline specifications."""
from pathlib import Path
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
OUT = HERE / "results"
FIG = HERE / "figures"
for folder in (OUT, FIG):
    folder.mkdir(exist_ok=True)
LABEL = ["", "步行", "上楼", "下楼", "静坐", "站立", "躺卧"]
IDS = np.arange(1, 7)
FEATURES = pd.read_csv(DATA / "features.txt", sep=r"\s+", header=None,
                       names=["id", "name"])
assert FEATURES.id.tolist() == list(range(1, 562))
NAMES = FEATURES.name.to_numpy()
# Disjoint groups. Keep the UCI feature IDs even for repeated frequency band names.
GROUPS = ["时域身体加速度", "时域重力加速度", "时域加速度变化率",
          "时域角速度", "时域角速度变化率", "时域模长",
          "频域身体加速度", "频域加速度变化率", "频域角速度", "频域模长", "方向夹角"]
GROUP = np.array(GROUPS)[np.searchsorted([40, 80, 120, 160, 200, 265,
                                          344, 423, 502, 554, 561], FEATURES.id)]
FEATURES["group"] = GROUP


def save(name, rows):
    df = pd.DataFrame(rows)
    df.to_csv(OUT / (name + ".csv"), index=False, float_format="%.10g", encoding="utf-8-sig")
    return df


def load(split):
    def read(key, dtype):
        path = DATA / "raw" / split / f"{key}_{split}.txt"
        return pd.read_csv(path, sep=r"\s+", header=None).to_numpy(dtype=dtype)
    x, y, s = read("X", float), read("y", int).ravel(), read("subject", int).ravel()
    n, people = {"train": (7352, 21), "test": (2947, 9)}[split]
    assert x.shape == (n, 561) and y.shape == s.shape == (n,)
    assert np.isfinite(x).all() and len(np.unique(s)) == people
    assert np.array_equal(np.unique(y), IDS) and (pd.crosstab(s, y) > 0).all().all()
    return x, y, s


def lr():
    return LogisticRegression(C=3.5, solver="lbfgs", max_iter=1000)


def score(y, pred):
    return dict(accuracy=(y == pred).mean(), macro_f1=f1_score(y, pred, average="macro"))


def baselines():
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from lightgbm import LGBMClassifier
    return {
        "SVM": make_pipeline(StandardScaler(), SVC(C=100, kernel="linear", random_state=42)),
        "logistic_regression": make_pipeline(StandardScaler(), lr()),
        "LightGBM": LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.1,
                                   num_leaves=7, min_child_samples=40, colsample_bytree=0.6,
                                   reg_lambda=1, random_state=42, n_jobs=4, verbosity=-1),
        "random_forest": RandomForestClassifier(n_estimators=300, max_depth=30, min_samples_leaf=1,
                                                class_weight="balanced", random_state=142,
                                                max_features="log2", n_jobs=4),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=21, weights="uniform", metric="manhattan", n_jobs=4)),
    }
