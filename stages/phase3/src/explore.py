"""Post-plan diagnostic. Cross-person directional support of the predicted class."""

from base import DATA, RES, FOLDS, raw_scores, matrix, save
from measures import select, risks, paired, f1, nll, risk_curve
from layers import signals, cut
from scipy.spatial import cKDTree
import numpy as np
import pandas as pd


def unit(X):
    q = X[:, 40:43]
    return q / np.maximum(1e-12, np.linalg.norm(q, axis=1, keepdims=True))


def distance(ref, y, g, query, h):
    out = np.full(len(query), np.nan)
    for c in np.unique(h):
        use = h == c
        people = np.unique(g[y == c])
        assert len(people) >= 3
        # Each person provides a single nearest distance. k=3 is fixed.
        d = np.stack([cKDTree(ref[(g == s) & (y == c)]).query(query[use])[0] for s in people])
        out[use] = np.partition(d, 2, axis=0)[2]
    assert np.isfinite(out).all()
    return out


def guard():
    X, m, y, f = matrix("raw3")
    g = m.subject.to_numpy()
    a = np.load(RES / "stress_predictions.npz")
    scen = a["scenario"]
    ref = unit(X)
    Z = np.stack([ref] + [unit(np.load(DATA / f"z_{k}.npy", mmap_mode="r")) for k in scen[1:]])
    pred = a["soft"].argmax(2)
    dg = a["gap"]
    d = np.empty_like(dg)
    combined = np.empty_like(dg)
    keep = np.empty((*dg.shape, 3), bool)
    pars = []
    for v in (*FOLDS, 0):
        ex = (v,) if v else ()
        p, h, tr = raw_scores("raw3", f, ex, True)
        va = f == v
        gi = signals(p, h)["Gap"]
        yp = p.mean(1).argmax(1)
        di = np.empty_like(gi)
        for j in np.unique(f[tr]):
            fit = tr & (f != j)
            mask = f[tr] == j
            assert set(g[fit]).isdisjoint(g[f == j])
            di[mask] = distance(ref[fit], y[fit], g[fit], ref[f == j], yp[mask])
        d[:, va] = distance(
            ref[tr], y[tr], g[tr], Z[:, va].reshape(-1, 3), pred[:, va].ravel()
        ).reshape(len(scen), -1)
        sg, sd = cut(gi, 0.95), cut(di, 0.95)
        both = np.maximum(gi / sg, di / sd)
        combined[:, va] = np.maximum(dg[:, va] / sg, d[:, va] / sd)
        limits = [cut(k, 0.9) for k in (gi, di, both)]
        keep[:, va] = np.stack([dg[:, va], d[:, va], combined[:, va]], axis=-1) <= limits
        pars.append(
            dict(fold=v, gap95=sg, dist95=sd, gap=limits[0], dist=limits[1], hybrid=limits[2])
        )
    save("guard_params", pars)
    np.savez_compressed(RES / "guard.npz", dist=d, hybrid=combined, keep=keep)
    blind = pd.read_csv(RES / "raw3_windows.csv").votes.to_numpy() == 5
    rows = []
    for i, k in enumerate(scen):
        for split, ix in [("cv", f > 0), ("review", f == 0)]:
            for j, (label, score) in enumerate([("Gap", dg), ("Support", d), ("Hybrid", combined)]):
                mask = keep[i, :, j]
                stats = risks(pred[i, ix] != y[ix], score[i, ix])
                rows.append(
                    dict(
                        split=split,
                        scenario=k,
                        method=label,
                        **select(y[ix], pred[i, ix], mask[ix]),
                        risk90=stats["risk90"],
                        aurc=stats["aurc"],
                        blind_passed=int((ix & mask & blind & (pred[i] != y)).sum())
                        if i == 0
                        else np.nan,
                    )
                )
    save("guard_cases", rows)


def extra():
    df = pd.read_csv(RES / "raw3_windows.csv")
    q = np.load(RES / "raw3_layers.npz")
    rows = []
    for s in sorted(df.subject.unique()):
        use = df.subject.to_numpy() == s
        part = df[use]
        y = part.y.to_numpy() - 1
        soft = part.h_Soft.to_numpy() - 1
        take = part.offset_index.to_numpy() % 2 == 0
        err = soft != y
        row = dict(
            subject=s,
            split=part.split.iloc[0],
            n=use.sum(),
            n_alt=int(take.sum()),
            soft=f1(y, soft),
            svm=f1(y, part.h_SVM.to_numpy() - 1),
            lgb=f1(y, part.h_LGB.to_numpy() - 1),
            nll_temp=nll(y, q["q_Temp"][use]),
            nll_soft=nll(y, q["q_Soft"][use]),
            gap=risk_curve(err, q["s_Gap"][use]).mean(),
            vote=risk_curve(err, q["s_Vote"][use]).mean(),
            alt_soft=f1(y[take], soft[take]),
            alt_svm=f1(y[take], part.h_SVM.to_numpy()[take] - 1),
        )
        rows.append(row)
    e = save("sensitivity_people", rows)
    pairs = []
    for split, z in e.groupby("split"):
        for a, b in [
            ("soft", "svm"),
            ("soft", "lgb"),
            ("alt_soft", "alt_svm"),
            ("nll_temp", "nll_soft"),
            ("gap", "vote"),
        ]:
            diff = z[a] - z[b]
            loo = (diff.sum() - diff) / (len(diff) - 1)
            pairs.append(
                dict(
                    split=split,
                    delta=a + "-" + b,
                    **paired(diff),
                    loo_min=loo.min(),
                    loo_max=loo.max(),
                )
            )
    save("sensitivity", pairs)


if __name__ == "__main__":
    extra()
    guard()
