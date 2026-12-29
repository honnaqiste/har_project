"""Fixed subject-matched UCI 240 contrasts. See docs/MATCHED_PLAN.md."""

import argparse
import hashlib
import os
from pathlib import Path

for _key in (
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

VIEWS = ("Uall", "Ukeep", "Base", "Flex")
KERNELS = {"linear": 100, "rbf": 5}
SEED = 20261227
PLAN_SHA = "07cf94c8200aae9cbc9ea7692d0bc424ff26bb17f0f698865453982769809436"
NAMES = [f"{k}_{v}" for k in KERNELS for v in VIEWS]
LABELS = list(range(1, 7))


def check(test, msg):
    if not test:
        raise ValueError(msg)


def get_data(work, split):
    f = work / "cache"
    u = pd.read_csv(f / f"uci_{split}.csv")
    b = pd.read_csv(f / f"bridge_{split}.csv")
    a = b.row.to_numpy() - 1
    check(
        (len(u), len(b)) == ((7352, 6752) if split == "train" else (2947, 2690)),
        "row counts",
    )
    check(
        np.array_equal(u.row, np.arange(1, len(u) + 1)) and np.all(np.diff(a) > 0),
        "row sequence",
    )
    check(np.array_equal(b.next_row, a + 2), "next row")
    for col in ("subject", "y"):
        check(
            np.array_equal(b[col], u[col].to_numpy()[a])
            and np.array_equal(b[col], u[col].to_numpy()[a + 1]),
            col,
        )
    folders = pd.read_csv(work / "inputs" / "subject_folds.csv").set_index("subject").fold
    if split == "train":
        check(
            set(u.subject) == set(folders.index) and set(folders) == set(range(1, 6)),
            "training fold map",
        )
        u["fold"] = u.subject.map(folders).astype(int)
    else:
        check(set(u.subject).isdisjoint(folders.index), "held-out subject overlap")
        u["fold"] = 0
    b["fold"] = u.fold.to_numpy()[a]
    x = np.load(f / f"uci_{split}.npy")
    features = {
        "Uall": x,
        "Ukeep": x[a],
        "Base": np.load(f / f"bridge_{split}.npy"),
        "Flex": np.load(f / f"bridge_{split}_flex.npy"),
    }
    meta = {"Uall": u, "Ukeep": b, "Base": b, "Flex": b}
    for k, v in features.items():
        check(v.shape == (len(meta[k]), 561) and np.isfinite(v).all(), f"features {k}")
    return features, meta


def fit(work, out, evidence):
    train, mt = get_data(work, "train")
    review, mr = get_data(work, "test")
    lineage = pd.read_csv(evidence / "lineage.csv.gz")
    events = []
    results = []
    for split, test, mm in [("cv", train, mt), ("review", review, mr)]:
        b = mm["Base"]
        pred = b.copy()
        pred.insert(0, "split", split)
        z = lineage.loc[lineage.split == split].reset_index(drop=True)
        for c in ["row", "subject", "y", "fold"]:
            check(np.array_equal(z[c], mm["Uall"][c]), f"lineage mismatch {split} {c}")
        check(
            np.array_equal(b.row, z.loc[z.eligible == 1, "row"]),
            f"eligible mismatch {split}",
        )
        for kernel, cost in KERNELS.items():
            for view in VIEWS:
                k = f"{kernel}_{view}"
                h = np.zeros(len(pred), int)
                for fold in sorted(b.fold.unique()):
                    use = mt[view].fold.to_numpy() != fold
                    to = b.fold.to_numpy() == fold
                    subjects = set(mt[view].subject[use])
                    check(
                        subjects == set(mt["Uall"].subject[mt["Uall"].fold != fold]),
                        "train subject mismatch",
                    )
                    check(subjects.isdisjoint(b.subject[to]), "train target overlap")
                    model = make_pipeline(
                        StandardScaler(),
                        SVC(C=cost, kernel=kernel, gamma="scale", random_state=42),
                    )
                    x = train[view][use]
                    y = mt[view].y.to_numpy()[use]
                    check(set(y) == set(LABELS), "train class loss")
                    model.fit(x, y)
                    # Uall is trained on all available rows, evaluated on the same subset as Ukeep.
                    target = test["Ukeep" if view == "Uall" else view][to]
                    h[to] = model.predict(target)
                    events.append(
                        dict(
                            split=split,
                            kernel=kernel,
                            view=view,
                            fold=fold,
                            train_n=len(y),
                            train_subjects=" ".join(map(str, sorted(subjects))),
                            test_n=int(to.sum()),
                            test_subjects=" ".join(map(str, sorted(set(b.subject[to])))),
                        )
                    )
                check(set(h) == set(LABELS), f"incomplete predictions {k}")
                print(split, k, (b.y.to_numpy() != h).sum(), flush=True)
                pred[k] = h
        merged = z[
            [
                "split",
                "row",
                "subject",
                "y",
                "fold",
                "SVM",
                "Soft",
                "wrong_models",
                "eligible",
                "bridge_Flex_Far",
            ]
        ].merge(
            pred,
            how="left",
            on=["split", "row", "subject", "y", "fold"],
            validate="one_to_one",
        )
        merged = merged.rename(columns={"bridge_Flex_Far": "Flex_Far"})
        for c in NAMES + ["Flex_Far", "next_row"]:
            merged[c] = merged[c].astype("Int64")
        results.append(merged)
    pd.DataFrame(events).to_csv(out / "folds.csv", index=False)
    frame = pd.concat(results, ignore_index=True)
    frame.to_csv(out / "windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return frame


def read_archive(frame, evidence):
    """Check lineage without loading any sensor signal or model files."""
    y = pd.read_csv(evidence / "lineage.csv.gz").rename(columns={"bridge_Flex_Far": "Flex_Far"})
    cols = [
        "split",
        "row",
        "subject",
        "y",
        "fold",
        "SVM",
        "Soft",
        "wrong_models",
        "eligible",
        "Flex_Far",
    ]
    pd.testing.assert_frame_equal(frame[cols], y[cols], check_dtype=False)
    for key, n, kept, people in [("cv", 7352, 6752, 21), ("review", 2947, 2690, 9)]:
        g = frame[frame.split == key].reset_index(drop=True)
        check(
            len(g) == n and np.array_equal(g.row, np.arange(1, n + 1)),
            key + " numbering",
        )
        check(
            g.subject.nunique() == people and g.groupby("subject").fold.nunique().max() == 1,
            key + " people",
        )
        j = np.flatnonzero(g.eligible.to_numpy())
        check(
            len(j) == kept and np.array_equal(g.loc[j, "next_row"], j + 2),
            key + " eligibility",
        )
        check(
            np.array_equal(
                g.loc[j, ["subject", "y", "fold"]],
                g.loc[j + 1, ["subject", "y", "fold"]],
            ),
            key + " link",
        )
        check(
            (g.eligible == 0).equals(g[NAMES + ["next_row", "Flex_Far"]].isna().all(axis=1)),
            key + " missing",
        )
        check(
            g.loc[j, NAMES + ["Flex_Far"]].isin(LABELS).all().all(),
            key + " predictions",
        )
    check(len(frame) == 10299, "rows")
    check(set(frame.subject.unique()) == set(range(1, 31)), "population")
    check(
        ((frame.split == "review") & (frame.wrong_models == 5)).sum() == 26,
        "26 historical cases",
    )


def audit_folds(frame, log):
    check(len(log) == 48, "fit count")
    seen = set()
    for r in log.itertuples():
        check(r.split == ("review" if r.fold == 0 else "cv"), "fold")
        check(
            r.fold in range(6) and r.view in VIEWS and r.kernel in KERNELS,
            "unknown run",
        )
        seen.add((r.kernel, r.view, r.fold))
        train = frame[(frame.split == "cv") & (frame.fold != r.fold)]
        if r.view != "Uall":
            train = train[train.eligible == 1]
        test = frame[(frame.split == r.split) & (frame.fold == r.fold) & (frame.eligible == 1)]
        for part, n, ids in [
            (train, r.train_n, r.train_subjects),
            (test, r.test_n, r.test_subjects),
        ]:
            check(
                len(part) == n and sorted(set(part.subject)) == list(map(int, ids.split())),
                "manifest",
            )
        check(set(train.subject).isdisjoint(test.subject), "subject overlap")
    check(len(seen) == 48, "replicated run")


def draws(n):
    import random

    rng = random.Random(SEED)
    return np.array([[int(n * rng.random()) for _ in range(n)] for _ in range(20000)])


def contrasts(frame):
    results = []
    pairs = []
    activity = []
    subjects = []
    for split, all_rows in frame.groupby("split", sort=False):
        b = all_rows[all_rows.eligible == 1].reset_index(drop=True)
        y = b.y.to_numpy()
        sub = b.subject.to_numpy()
        same = np.flatnonzero(b.wrong_models.to_numpy() == 5)
        ppl = np.unique(sub)
        count = np.bincount(np.searchsorted(ppl, sub))
        boot = draws(len(ppl))
        den = count[boot].sum(1)
        errs = {}
        for k in NAMES + ["Flex_Far"]:
            v = b[k].to_numpy(dtype=int)
            err = v != y
            errs[k] = err
            ss = np.isin(y, [4, 5]) & (v + y == 9)
            check(np.all(~ss | err), "sit/stand")
            f = []
            for i, person in enumerate(ppl):
                hit = sub == person
                f.append(f1_score(y[hit], v[hit], labels=LABELS, average="macro", zero_division=0))
                subjects.append(
                    dict(
                        split=split,
                        model=k,
                        subject=person,
                        n=count[i],
                        errors=err[hit].sum(),
                        sitstand=ss[hit].sum(),
                        macro_f1=f[-1],
                    )
                )
            for c in LABELS:
                use = y == c
                activity.append(
                    dict(
                        split=split,
                        model=k,
                        y=c,
                        n=use.sum(),
                        errors=err[use].sum(),
                        recall=1 - err[use].mean(),
                    )
                )
            results.append(
                dict(
                    split=split,
                    model=k,
                    n=len(y),
                    errors=err.sum(),
                    acc=1 - err.mean(),
                    person_f1=np.mean(f),
                    worst_f1=min(f),
                    sitstand=ss.sum(),
                    dynamic=(err & (y <= 3)).sum(),
                    shared5_n=len(same),
                    shared5_correct=(~err[same]).sum(),
                    ref_disagreements=(b.SVM != v).sum() if k == "linear_Uall" else "",
                )
            )
        for kernel in KERNELS:
            seq = [f"{kernel}_{v}" for v in VIEWS] + ["Flex_Far"]
            for a, z in [*zip(seq, seq[1:]), (seq[0], seq[-1]), (seq[1], seq[3])]:
                net = errs[a].astype(int) - errs[z].astype(int)
                by = np.array([net[sub == u].sum() for u in ppl])
                low, high = np.quantile(100 * by[boot].sum(1) / den, [0.025, 0.975])
                pairs.append(
                    dict(
                        split=split,
                        base=a,
                        new=z,
                        n=len(y),
                        corrected=(net == 1).sum(),
                        introduced=(net == -1).sum(),
                        shared=(errs[a] & errs[z]).sum(),
                        improved=(by > 0).sum(),
                        tied=(by == 0).sum(),
                        worse=(by < 0).sum(),
                        delta_pp=100 * net.mean(),
                        low_pp=low,
                        high_pp=high,
                    )
                )
    return {
        "summary": pd.DataFrame(results),
        "pairs": pd.DataFrame(pairs),
        "people": pd.DataFrame(subjects),
        "by_class": pd.DataFrame(activity),
        "shared5": frame.loc[frame.wrong_models == 5],
    }


def write_or_check(out, evidence, replay, factorial=None):
    frame = pd.read_csv(out / "windows.csv.gz")
    read_archive(frame, evidence)
    audit_folds(frame, pd.read_csv(out / "folds.csv"))
    if factorial is not None:
        a = pd.read_csv(factorial / "windows.csv.gz")
        a = a[a.track == "bridge"]
        b = frame[(frame.split == "cv") & (frame.eligible == 1)]
        for y, z in [
            ("row", "row"),
            ("subject", "subject"),
            ("fold", "fold"),
            ("y", "y"),
            ("Base_rbf", "rbf_Base"),
            ("Flex561_rbf", "rbf_Flex"),
        ]:
            check(np.array_equal(a[y], b[z]), "factorial " + y)
        print("RBF matched both factorial predictions", len(a) * 2)
    for key, df in contrasts(frame).items():
        path = out / (key + ".csv")
        if replay:
            # Formatting doubles to 10 decimals is only for archived statistics.
            from io import StringIO

            expected = pd.read_csv(StringIO(df.to_csv(index=False, float_format="%.10f")))
            pd.testing.assert_frame_equal(
                expected, pd.read_csv(path), check_exact=False, rtol=1e-9, atol=1e-9
            )
        else:
            if key == "shared5":
                df = df.copy()
                for col in ["next_row", "Flex_Far"] + NAMES:
                    df[col] = df[col].astype("Int64")
            df.to_csv(path, index=False, float_format="%.10f")
    print(
        "Matched 128/150 starts: verified 6,752 + 2,690; held-out subjects, 48 fits, shared cases"
    )


def check_cases(work, out):
    """Re-check raw 64x6 overlaps for the upstream five-way errors when ZIP available."""
    from io import BytesIO
    from zipfile import ZipFile

    f = pd.read_csv(out / "shared5.csv")
    b = f.loc[f.split == "review"]
    cases = b.row.to_numpy()
    with (
        ZipFile(work / "inputs/uci240.zip") as outer,
        ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
    ):
        w = np.stack(
            [
                np.loadtxt(
                    BytesIO(z.read(f"UCI HAR Dataset/test/Inertial Signals/{key}_{s}_test.txt"))
                )
                for key in ("total_acc", "body_gyro")
                for s in "xyz"
            ],
            axis=2,
        )
    n = (w[cases - 1, 64:] == w[cases, :64]).sum((1, 2))
    status = pd.read_csv(work / "cache/uci_test.csv")
    check(np.array_equal((n == 384).astype(int), b.eligible), "shared cases: raw overlap")
    check(
        np.array_equal(
            status.iloc[cases - 1][["subject", "y"]], status.iloc[cases][["subject", "y"]]
        ),
        "shared cases: subject or activity changed",
    )
    print(
        "Shared cases with incomplete overlap, (official test row, matching values of 384):",
        [(int(i), int(j)) for i, j in zip(cases, n) if j < 384],
    )


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, help="directory with cache/ and inputs/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--evidence", type=Path, default=root / "results" / "evidence")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--factorial", type=Path, help="optional cross-check of matched RBF predictions")
    args = p.parse_args()
    plan = root / "docs" / "MATCHED_PLAN.md"
    if not plan.is_file():
        plan = Path(__file__).resolve().parent / "MATCHED_PLAN.md"
    # Accept text checkouts with CRLF line endings.
    check(
        hashlib.sha256(plan.read_text(encoding="utf8").encode("utf8")).hexdigest() == PLAN_SHA,
        "protocol changed",
    )
    if not args.replay:
        if not args.work:
            p.error("--work is needed for training")
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            p.error("use a fresh destination or --replay")
        fit(args.work, args.out, args.evidence)
    write_or_check(args.out, args.evidence, args.replay, args.factorial)
    if args.work is not None:
        check_cases(args.work, args.out)


if __name__ == "__main__":
    main()
