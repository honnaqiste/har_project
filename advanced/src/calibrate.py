"""Subject-nested post-hoc calibration. Never infer group membership from test responses."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, average_precision_score

BUDGETS = (90, 95, 98, 99)
EPS = 1e-12
COLS = [f"s{i}" for i in range(1, 7)]


def norm(p, eps=EPS):
    if (
        p.ndim != 2
        or p.shape[1] != 6
        or not np.isfinite(p).all()
        or p.min() < 0
        or not np.allclose(p.sum(1), 1)
    ):
        raise ValueError("invalid score vector")
    z = np.maximum(p, eps)
    return z / z.sum(axis=1, keepdims=True)


def scale(p, temp, eps=EPS):
    return softmax(np.log(norm(p, eps)) / np.asarray(temp).reshape(-1, 1), axis=1)


def losses(p, y):
    return -np.log(np.maximum(p[np.arange(len(y)), y - 1], 1e-300))


def avgwt(g):
    _, j, n = np.unique(g, return_inverse=True, return_counts=True)
    return 1 / (len(n) * n[j])


def temperature(p, y, g, eps=EPS):
    w = avgwt(g)

    def objective(t):
        return w @ losses(scale(p, t, eps), y)

    return float(minimize_scalar(objective, bounds=(0.1, 10), method="bounded").x)


def route(p):
    j = p.argmax(1)
    return np.where(j < 3, 0, np.where(j < 5, 1, 2))


def apply(p, a):
    q = scale(p, a["temperature"])
    b = scale(p, np.asarray(a["branch_T"])[route(p)])
    b = (1 - a["mix"]) * b + a["mix"] / 6
    return {
        "Raw": norm(p),
        "Temp": q,
        "BranchMix": b,
        "Raw6": norm(p, 1e-6),
        "Temp6": scale(p, a["t6"], 1e-6),
        "Raw3": norm(p, 1e-3),
        "Temp3": scale(p, a["t3"], 1e-3),
    }


def gap(p):
    s = np.sort(p, axis=1)
    return s[:, -1] - s[:, -2]


def measures(z):
    return {
        "raw": z["Raw"].max(1),
        "temp": z["Temp"].max(1),
        "gap": gap(z["Raw"]),
        "branch": z["BranchMix"].max(1),
    }


def threshold(score, b):
    # Fold-specific minimum admitted score. Keep the full tie block.
    return float(np.sort(score)[-int(np.ceil(len(score) * b / 100))])


def fit(p, y, g):
    a = dict(
        temperature=temperature(p, y, g),
        t6=temperature(p, y, g, 1e-6),
        t3=temperature(p, y, g, 1e-3),
    )
    b = route(p)
    # Lying has a singleton decision, hence no temperature parameter is estimated.
    a["branch_T"] = [
        temperature(p[b == k], y[b == k], g[b == k]) if (b == k).any() else a["temperature"]
        for k in (0, 1)
    ] + [1.0]
    pp = scale(p, np.asarray(a["branch_T"])[b])
    w = avgwt(g)
    a["mix"] = float(
        minimize_scalar(
            lambda fraction: w @ losses((1 - fraction) * pp + fraction / 6, y),
            bounds=(0, 0.2),
            method="bounded",
        ).x
    )
    a["limits"] = {
        k: {str(b): threshold(v, b) for b in BUDGETS} for k, v in measures(apply(p, a)).items()
    }
    return a


def read(folder, t, e):
    with np.load(folder / f"{t}_{e}.npz", allow_pickle=False) as z:
        df = pd.DataFrame({k: z[k] for k in ("row", "subject", "fold", "y")})
        df[COLS] = z["score"]
        return df, set(z["train"])


def chunks(folder, t):
    # Pair fits are reused symmetrically. The score for an inner person excludes BOTH folds.
    m = {}
    tr = {}
    for f in range(6):
        m[f], tr[f] = read(folder, t, str(f))
    dev = pd.concat([m[k] for k in range(1, 6)]).sort_values("row")
    ids = set(dev.subject)
    assert len(ids) == 21 and len(set(m[0].subject)) == 9 and not ids & set(m[0].subject)
    assert not dev.row.duplicated().any() and not m[0].row.duplicated().any()
    assert all(set(m[k].fold) == {k} and tr[k] == ids - set(m[k].subject) for k in m)
    for f, out in m.items():
        parts = []
        trace = []
        for j in range(1, 6):
            if f == j:
                continue
            code = "".join(sorted(str(j) + (str(f) if f else "")))
            both, train = read(folder, t, code)
            block = both[both.fold == j]
            expected = tr[f] - set(m[j].subject)
            if train != expected or (set(out.subject) | set(block.subject)) & train:
                raise ValueError("unseen-person rule violated")
            pd.testing.assert_frame_equal(
                block.iloc[:, :4].reset_index(drop=True), m[j].iloc[:, :4]
            )
            parts.append(block)
            trace.append(
                dict(
                    track=t,
                    outer=f,
                    inner=j,
                    exclusion=code,
                    n=len(block),
                    fitted=" ".join(map(str, sorted(train))),
                    calibrating=" ".join(map(str, sorted(set(block.subject)))),
                    evaluating=" ".join(map(str, sorted(set(out.subject)))),
                )
            )
        inn = pd.concat(parts, ignore_index=True)
        assert not inn.row.duplicated().any() and not (set(inn.subject) & set(out.subject))
        assert set(inn.subject) == tr[f] and len(inn) == len(dev) - (len(out) if f else 0)
        yield f, inn, out, trace


def crossfit(folder, t):
    rows = []
    pars = {}
    trace = []
    for f, inn, out, checks in chunks(folder, t):
        trace.extend(checks)
        a = fit(inn[COLS].values, inn.y.values, inn.subject.values)
        pars[str(f)] = a
        z = apply(out[COLS].values, a)
        v = out.iloc[:, :4].copy()
        v["track"] = t
        v["split"] = "cv" if f else "review"
        v["pred"] = out[COLS].values.argmax(1) + 1
        for k, p in z.items():
            assert (p.argmax(1) + 1 == v.pred.values).all()
            for i in range(6):
                v[f"{k}{i}"] = p[:, i]
        for k, s in measures(z).items():
            v[k + "_conf" if k != "gap" else k] = s
            for b in BUDGETS:
                v[f"{k}_keep{b}"] = (s >= a["limits"][k][str(b)]).astype(int)
                if k == "temp":
                    v[f"keep{b}"] = v[f"{k}_keep{b}"]
        rows.append(v)
    return pd.concat(rows, ignore_index=True).sort_values(["split", "row"]), pars, trace


def ece(conf, err, bins=15):
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return np.abs(np.bincount(b, weights=conf - 1 + err)).sum() / len(b), b


def risk(conf, err):
    """Expected cumulative selective risk at k retained windows, random within exact ties."""
    u = (-conf).argsort(kind="stable")
    s = conf[u]
    start = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    n = np.diff(np.r_[start, len(conf)])
    expected = np.repeat(np.add.reduceat(err.astype(int)[u], start) / n, n)
    return expected.cumsum() / np.arange(1, len(u) + 1)


def assess(v, store):
    def add(name, **r):
        store.setdefault(name, []).append(dict(track=t, split=part, **r))

    t = v.track.iloc[0]
    part = v.split.iloc[0]
    g = v.subject.values
    y = v.y.values
    err = v.pred.values != y
    n = len(v)
    base = None
    for method in ["Raw", "Temp", "BranchMix", "Raw6", "Temp6", "Raw3", "Temp3"]:
        p = v[[f"{method}{i}" for i in range(6)]].values
        conf = p.max(1)
        loss = losses(p, y)
        br = ((p - np.eye(6)[y - 1]) ** 2).sum(1)
        e, bins = ece(conf, err)
        add(
            "summary",
            method=method,
            n=n,
            errors=err.sum(),
            person_nll=avgwt(g) @ loss,
            nll=loss.mean(),
            brier=br.mean(),
            ece15=e,
            ece10=ece(conf, err, 10)[0],
            ece20=ece(conf, err, 20)[0],
            mean_conf=conf.mean(),
            wrong99=((conf >= 0.99) & err).sum(),
        )
        for j in range(15):
            i = bins == j
            if i.any():
                add(
                    "bins",
                    method=method,
                    bin=j,
                    n=i.sum(),
                    accuracy=1 - err[i].mean(),
                    confidence=conf[i].mean(),
                    errors=err[i].sum(),
                )
        if method.startswith("Raw"):
            base = loss
        else:
            d = np.array([(loss - base)[g == s].mean() for s in np.unique(g)])
            rng = np.random.default_rng(20261227)
            low, h = np.quantile(rng.choice(d, (20000, len(d))).mean(1), [0.025, 0.975])
            add(
                "contrasts",
                method=method,
                delta=d.mean(),
                low=low,
                high=h,
                improved=(d < 0).sum(),
                worse=(d > 0).sum(),
            )
        if method in ["Raw", "Temp", "BranchMix"]:
            for s in np.unique(g):
                i = g == s
                add(
                    "people",
                    method=method,
                    subject=s,
                    n=i.sum(),
                    errors=err[i].sum(),
                    nll=loss[i].mean(),
                    brier=br[i].mean(),
                    ece15=ece(conf[i], err[i])[0],
                )
    for method in ("raw", "gap", "temp", "branch"):
        s = v[method + "_conf" if method != "gap" else method].values
        curve = risk(s, err)
        add(
            "ranking",
            method=method,
            aurc=curve.mean(),
            auroc=roc_auc_score(err, -s),
            ap=average_precision_score(err, -s),
            prevalence=err.mean(),
            risk90=curve[int(np.ceil(0.90 * n)) - 1],
        )
        for j in np.unique(np.r_[np.linspace(1, n, 201).astype(int), np.arange(n - 100, n + 1)]):
            add("curve", method=method, kept=j, coverage=j / n, risk=curve[j - 1])
        for b in (*BUDGETS, 100):
            keep = v[f"{method}_keep{b}"].values.astype(bool) if b != 100 else np.ones(n, bool)
            cases = []
            for person in np.unique(g):
                ii = g == person
                k = keep & ii
                a = dict(
                    method=method,
                    target=b,
                    subject=person,
                    n=ii.sum(),
                    kept=k.sum(),
                    coverage=k.sum() / ii.sum(),
                    errors=err[k].sum(),
                    risk=err[k].mean() if k.any() else np.nan,
                )
                cases.append(a)
                add("policy_people", **a)
            add(
                "policy",
                method=method,
                target=b,
                n=n,
                kept=keep.sum(),
                coverage=keep.mean(),
                errors=err[keep].sum(),
                risk=err[keep].mean(),
                deferred_correct=(~keep & ~err).sum(),
                caught=(~keep & err).sum(),
                deferred=(~keep).sum(),
                min_coverage=min(r["coverage"] for r in cases),
                max_risk=np.nanmax([r["risk"] for r in cases]),
            )
            for j in range(1, 7):
                i = y == j
                add(
                    "policy_class",
                    method=method,
                    target=b,
                    label=j,
                    n=i.sum(),
                    kept=keep[i].sum(),
                    coverage=keep[i].mean(),
                    errors=(err & i & keep).sum(),
                    deferred_correct=(~keep & ~err & i).sum(),
                )


def run(folder, out, reference, tracks=("raw3", "bridge")):
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    windows = []
    params = {}
    baseline = pd.read_csv(reference)
    for t in tracks:
        v, a, d = crossfit(folder, t)
        params[t] = a
        tables.setdefault("isolation", []).extend(d)
        for split, m in v.groupby("split"):
            x = baseline[(baseline.track == t) & (baseline.split == split)].sort_values("row")
            for k in ["row", "subject", "y", "pred"]:
                diff = int((x["Flex_Far" if k == "pred" else k].values != m[k].values).sum())
                if diff:
                    raise ValueError(f"{t} {split} {k} differs from phase 7 in {diff} rows")
            assess(m, tables)
        windows.append(
            v[
                [
                    "track",
                    "split",
                    "row",
                    "subject",
                    "y",
                    "fold",
                    "pred",
                    "raw_conf",
                    "temp_conf",
                    "gap",
                    "branch_conf",
                ]
                + [k for k in v if "keep" in k]
            ]
        )
    pd.concat(windows).to_csv(
        out / "windows.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    (out / "parameters.json").write_text(json.dumps(params, indent=2, allow_nan=False) + "\n")
    print(
        pd.DataFrame(tables["summary"])
        .query("method in ['Raw','Temp','BranchMix']")
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    run(args.scores, args.out, args.reference, ("raw3",) if args.main_only else ("raw3", "bridge"))
