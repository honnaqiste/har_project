"""Post-plan checks for a strong singleton, robustness net of clean gain, and label isolation."""

from base import RES, TRACKS, FOLDS, raw_scores, matrix, save
from layers import fit, calibrate, cut
from measures import paired, risk_curve, f1, nll, select, calibration, risks
import numpy as np
import pandas as pd


def gap(p):
    return 1 - np.diff(np.sort(p)[:, -2:], axis=1).ravel()


def run():
    pars = []
    summ = []
    audit = []
    paired_rows = []
    for track in TRACKS:
        _, m, y, f = matrix(track)
        g = m.subject.to_numpy()
        z = np.load(RES / f"{track}_layers.npz")
        base = z["b_p"][:, 2, :]
        score = gap(base)
        keep = np.empty(len(f), bool)
        qt = np.empty_like(base)
        for j in (*FOLDS, 0):
            ex = (j,) if j else ()
            p, _, tr = raw_scores(track, f, ex, True)
            q = p[:, 2, :]
            va = f == j
            prob, T = calibrate(q, y[tr], base[va])
            qt[va] = prob["Temp"]
            lim = cut(gap(q), 0.9)
            keep[va] = score[va] <= lim
            pars.append(dict(track=track, fold=j, temperature=T, limit=lim))
            # Repeat the full outer downstream pipeline after replacing ALL evaluation labels.
            alt = y.copy()
            alt[va] = (y[va] + 1) % 6
            mask, _, _, out, probs, sc, gates, *_ = fit(track, ex, alt, f, g)
            assert np.array_equal(mask, va)
            for k, h in out.items():
                assert np.array_equal(h + 1, z["h_" + k][va])
            for k, b in gates.items():
                assert np.array_equal(b, z["k_" + k][va])
            for prefix, d in [("q_", probs), ("s_", sc)]:
                for k, v in d.items():
                    assert np.allclose(v, z[prefix + k][va], rtol=1e-9, atol=1e-10)
            audit.append(
                dict(
                    track=track,
                    fold=j,
                    replaced=int(va.sum()),
                    decisions=len(out),
                    policies=len(gates),
                    changed=0,
                )
            )
        np.savez_compressed(RES / f"{track}_lgb.npz", q=qt, keep=keep, gap=score)
        for split, ix in [("cv", f > 0), ("review", f == 0)]:
            people = np.unique(g[ix])
            vals = {}
            for model, qhat, accepted, rank in [
                ("Soft", z["q_Temp"], z["k_Gap_90"], z["s_Gap"]),
                ("LGB", qt, keep, score),
            ]:
                a = qhat.argmax(1)
                assert np.array_equal(a + 1, z["h_" + model])
                cal = calibration(y[ix], qhat[ix])
                rk = risks(y[ix] != a[ix], rank[ix])
                vals[model] = np.array(
                    [
                        [
                            f1(y[g == s], a[g == s]),
                            nll(y[g == s], qhat[g == s]),
                            risk_curve(y[g == s] != a[g == s], rank[g == s]).mean(),
                        ]
                        for s in people
                    ]
                )
                summ.append(
                    dict(
                        track=track,
                        split=split,
                        model=model,
                        **select(y[ix], a[ix], accepted[ix]),
                        **cal,
                        risk90=rk["risk90"],
                        aurc=rk["aurc"],
                        person_f1=vals[model][:, 0].mean(),
                    )
                )
            for col, diff in zip(["F1", "NLL", "AURC"], (vals["Soft"] - vals["LGB"]).T):
                paired_rows.append(dict(track=track, split=split, endpoint=col, **paired(diff)))
    save("strong", summ)
    save("strong_params", pars)
    save("strong_pairs", paired_rows)
    save("label_audit", audit)
    d = pd.read_csv(RES / "stress_people.csv")
    rows = []
    for split, t in d.groupby("split"):
        x = t.groupby(["kind", "level", "subject", "model"]).f1.mean().unstack()
        gain = x.joint - x.plain
        for (kind, level), r in gain.groupby(level=["kind", "level"]):
            if kind == "clean":
                continue
            delta = r.droplevel(["kind", "level"]) - gain.loc[("clean", 0)]
            rows.append(dict(split=split, kind=kind, level=level, **paired(delta)))
    save("net_robustness", rows)


if __name__ == "__main__":
    run()
