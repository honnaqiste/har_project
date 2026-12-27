"""Authenticated-by-checksum UCI downloads and two independent input matrices."""

from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from hashlib import sha256
import json
import shutil
import urllib.request
import numpy as np
import pandas as pd
from features import extract

import os

ROOT = Path(os.environ.get("HAR_WORK", Path(__file__).resolve().parents[1])).resolve()
DATA = ROOT / "cache"
RES = ROOT / "results"
FIG = ROOT / "figures"
LABELS = ["步行", "上楼", "下楼", "静坐", "站立", "躺卧"]
TRACKS = ["raw3", "bridge"]
SOURCES = {
    "uci240.zip": (
        "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031",
    ),
    "uci341.zip": (
        "https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip",
        "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09",
    ),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def writej(path, content):
    path.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )


def digest(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def download():
    for p in (DATA, RES, FIG):
        p.mkdir(exist_ok=True, parents=True)
    for name, (url, expected) in SOURCES.items():
        p = ROOT / "inputs" / name
        if not p.exists():
            temp = p.with_suffix(".part")
            print("Downloading", url, flush=True)
            with (
                urllib.request.urlopen(url, timeout=120) as source,
                temp.open("wb") as out,
            ):
                shutil.copyfileobj(source, out)
            require(
                digest(temp) == expected,
                f"Unexpected archive {name}, check UCI version",
            )
            temp.replace(p)
        require(digest(p) == expected, f"Checksum mismatch {name}")
    writej(RES / "sources.json", SOURCES)


def read(z, path, dtype=float):
    return np.loadtxt(BytesIO(z.read(path)), dtype=dtype)


def official():
    with (
        ZipFile(ROOT / "inputs" / "uci240.zip") as outer,
        ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
    ):
        prefix = "UCI HAR Dataset/"
        names = z.read(prefix + "features.txt").decode("latin1").splitlines()
        names = [s.split(maxsplit=1)[1].strip() for s in names if s.strip()]
        idsets = {}
        for split in ("train", "test"):

            def get(what, kind=int):
                return read(z, f"{prefix}{split}/{what}_{split}.txt", kind)

            ids = get("subject")
            idsets[split] = np.unique(ids)
            save(
                "uci",
                split,
                get("X", float),
                pd.DataFrame(dict(row=np.arange(1, len(ids) + 1), subject=ids, y=get("y"))),
                names,
            )
        return idsets


def intervals(start, end):
    # Intersection of plausible 0- and 1-based closed annotations.
    # Python zero-based [start, end) never borrows points from the next label.
    return range(start, end - 150 + 1, 75)


def raw(idsets):
    with ZipFile(ROOT / "inputs" / "uci341.zip") as z:
        lab = read(z, "RawData/labels.txt", int)
        rows = []
        windows = []
        audit = []
        for exp in np.unique(lab[:, 0]):
            seq = lab[lab[:, 0] == exp]
            subject = seq[0, 1]
            require(
                np.all(seq[:, 1] == subject) and np.all(seq[1:, 3] > seq[:-1, 4]),
                "annotation order",
            )

            def signal(key):
                return read(z, f"RawData/{key}_exp{exp:02d}_user{subject:02d}.txt")

            acc, gyro = signal("acc"), signal("gyro")
            require(acc.shape == gyro.shape and acc.shape[1] == 3, "sensor alignment")
            sensor = np.column_stack([acc, gyro])
            require(np.isfinite(sensor).all(), "missing raw values")
            for _, sid, y, start, end in seq:
                require(0 <= start < end <= len(sensor), "out-of-range annotation")
                positions = list(intervals(start, end)) if 1 <= y <= 6 else []
                audit.append([exp, sid, y, start, end, len(sensor), len(positions)])
                for j, i in enumerate(positions):
                    windows.append(sensor[i : i + 150])
                    rows.append([sid, y, exp, start, end, i, i + 150, j])
    pd.DataFrame(
        audit,
        columns=[
            "experiment",
            "subject",
            "y",
            "start",
            "end",
            "n_samples",
            "n_windows",
        ],
    ).to_csv(RES / "annotations.csv", index=False)
    meta = pd.DataFrame(
        rows,
        columns=[
            "subject",
            "y",
            "experiment",
            "segment_start",
            "segment_end",
            "start0",
            "stop0",
            "offset_index",
        ],
    )
    for split, ids in idsets.items():
        use = meta.subject.isin(ids)
        df = meta[use].reset_index(drop=True)
        df.insert(0, "row", np.arange(1, len(df) + 1))
        w = np.stack(windows)[use]
        batches = []
        for i in range(0, len(w), 192):
            a, names = extract(w[i : i + 192])
            batches.append(a)
        save("raw3", split, np.vstack(batches), df, names, w)


def save(track, split, X, meta, names, w=None):
    require(
        len(names) == 561 and X.shape == (len(meta), 561) and np.isfinite(X).all(),
        "feature matrix",
    )
    require(
        (pd.crosstab(meta.subject, meta.y) > 0).all().all() and set(meta.y) == set(range(1, 7)),
        "class coverage",
    )
    print(track, split, X.shape, meta.subject.nunique(), flush=True)
    np.save(DATA / f"{track}_{split}.npy", X)
    if w is not None:
        np.save(DATA / f"windows_{split}.npy", w)
    meta.to_csv(DATA / f"{track}_{split}.csv", index=False)
    pd.DataFrame({"column": np.arange(1, 562), "name": names}).to_csv(
        RES / f"{track}_features.csv", index=False
    )


def load(track, split="train"):
    X = np.load(DATA / f"{track}_{split}.npy")
    meta = pd.read_csv(DATA / f"{track}_{split}.csv")
    names = pd.read_csv(RES / f"{track}_features.csv").name.tolist()
    return X, meta, names


def audit(track):
    a, m, names = load(track)
    b, n, _ = load(track, "test")
    require(
        set(m.subject).isdisjoint(n.subject)
        and m.subject.nunique() == 21
        and n.subject.nunique() == 9,
        "subjects",
    )
    combined = np.vstack([a, b])
    duplicates = len(combined) - len(np.unique(combined, axis=0))
    require(duplicates == 0, "duplicate feature rows")
    require(set(m.subject) | set(n.subject) == set(range(1, 31)), "subject range")
    check = dict(
        duplicates=duplicates,
        missing=int(np.isnan(combined).sum()),
        repeated_names=len(names) - len(set(names)),
        train_constants=int((np.ptp(a, axis=0) == 0).sum()),
        duplicate_train_columns=561 - len(np.unique(a.T, axis=0)),
    )
    for s, df in [("train", m), ("test", n)]:
        check[s] = {
            "subjects": sorted(map(int, df.subject.unique())),
            "counts": df.y.value_counts().sort_index().tolist(),
            "n": len(df),
        }
    return check


def pairs(signal, meta):
    # Common 64 x 6 subarrays must match exactly. Also rule out repeated starts.
    same = (np.diff(meta.subject.values) == 0) & (np.diff(meta.y.values) == 0)
    match = np.all(signal[:-1, 64:] == signal[1:, :64], axis=(1, 2))
    keys = [sha256(a[:64].tobytes()).digest() for a in signal]
    freq = Counter(keys)
    unique = np.array([freq[k] == 1 for k in keys[1:]])
    idx = np.flatnonzero(same & match & unique)
    windows = np.concatenate([signal[idx], signal[idx + 1, 64:86]], axis=1)
    stats = dict(
        same=int(same.sum()),
        discontinuous=int((same & ~match).sum()),
        ambiguous=int((same & match & ~unique).sum()),
        kept=len(idx),
    )
    require(
        windows.shape == (len(idx), 150, 6) and np.isfinite(windows).all(),
        "bridge signal",
    )
    return idx, windows, stats


def joined(split):
    with (
        ZipFile(ROOT / "inputs" / "uci240.zip") as outer,
        ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
    ):
        signal = np.stack(
            [
                read(
                    z,
                    f"UCI HAR Dataset/{split}/Inertial Signals/{source}_{axis}_{split}.txt",
                )
                for source in ["total_acc", "body_gyro"]
                for axis in "xyz"
            ],
            axis=2,
        )
    _, meta, names = load("uci", split)
    idx, w, stats = pairs(signal, meta)
    return meta, idx, w, stats


def build(split):
    meta, idx, w, stats = joined(split)
    df = meta.iloc[idx].copy().reset_index(drop=True)
    df["next_row"] = idx + 2
    require((pd.crosstab(df.subject, df.y) > 0).all().all(), "missing class")
    X = np.vstack([extract(w[i : i + 192])[0] for i in range(0, len(w), 192)])
    np.save(DATA / f"bridge_windows_{split}.npy", w)
    print(split, stats, flush=True)
    return X, df, stats


if __name__ == "__main__":
    download()
    ids = official()
    raw(ids)
    stats = {}
    for split in ("train", "test"):
        X, df, stats[split] = build(split)
        save("bridge", split, X, df, pd.read_csv(RES / "raw3_features.csv").name.tolist())
    writej(RES / "bridge_join.json", stats)
    writej(RES / "audit.json", {t: audit(t) for t in TRACKS})
