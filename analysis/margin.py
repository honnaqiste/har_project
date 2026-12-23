"""Attribute SVM pairwise score shifts, weighting each eligible subject equally."""
from itertools import combinations
from common import np, pd, IDS, LABEL, FEATURES, GROUPS, GROUP, OUT, save, load, baselines


def run():
    x, y, _ = load("train")
    t, u, v = load("test")
    model = baselines()["SVM"].fit(x, y)
    pred = pd.read_csv(OUT / "predictions.csv").SVM.to_numpy()
    assert np.array_equal(model.predict(t), pred)
    z = model[0].transform(t)
    svm = model[1]
    svm.decision_function_shape = "ovo"
    votes = svm.decision_function(z)
    # libsvm multiclass scores favor the first class when positive.
    assert np.allclose(z @ svm.coef_.T + svm.intercept_, votes, atol=1e-7)
    pairs = list(combinations(IDS, 2))
    counts = np.zeros((len(u), len(IDS)), dtype=int)
    for j, (a,b) in enumerate(pairs):
        counts[:, a-1] += votes[:, j] > 0
        counts[:, b-1] += votes[:, j] <= 0
    assert np.array_equal(1 + counts.argmax(1), pred)
    rows, subject_rows, columns, group_rows = [], [], [], []
    for a, b in sorted(set(zip(u[u!=pred], pred[u!=pred]))):
        j = pairs.index(tuple(sorted((a,b))))
        # Orient every score so that positive values favor the incorrect alternative b.
        sign = 1 if b < a else -1
        w = sign * svm.coef_[j]
        intercept = sign * svm.intercept_[j]
        bad, good = (u==a) & (pred==b), (u==a) & (pred==a)
        score = sign * votes[:, j]
        pair = f"{LABEL[a]}→{LABEL[b]}"
        contrib = []
        for p in np.unique(v[bad]):
            e, c = bad & (v==p), good & (v==p)
            if not c.any():
                continue
            shift = w * (z[e].mean(0) - z[c].mean(0))
            assert np.isclose(shift.sum(), score[e].mean() - score[c].mean())
            contrib.append(shift)
            subject_rows.append(dict(pair=pair, subject=p, n_bad=e.sum(), n_good=c.sum(),
                                     correct_score=score[c].mean(), error_score=score[e].mean(),
                                     score_shift=shift.sum()))
        if not contrib:
            continue
        avg = np.mean(contrib, 0)
        assert np.allclose(z @ w + intercept, score, atol=1e-7)
        columns.append(FEATURES.assign(pair=pair, shift=avg, coef=w,
                                      positive_subjects=(np.array(contrib)>0).sum(0)))
        for group in GROUPS:
            vals = np.array(contrib)[:, GROUP==group].sum(1)
            group_rows.append(dict(pair=pair, group=group, shift=vals.mean(), subjects=len(vals),
                                   positive_subjects=(vals > 0).sum()))
        rows.append(dict(pair=pair, subjects=len(contrib), errors=bad.sum(),
                         bad_votes_for_target=(score[bad]>0).sum(), shift=avg.sum()))
    print(save("svm_margin", rows).round(4).to_string(index=False))
    save("svm_margin_subjects", subject_rows)
    col = save("svm_margin_features", pd.concat(columns).sort_values("shift", ascending=False))
    group = save("svm_margin_groups", pd.DataFrame(group_rows).sort_values("shift", ascending=False))
    for pair in ("静坐→站立","站立→静坐","下楼→上楼","上楼→步行"):
        print(group[group.pair==pair].head(4).round(4).to_string(index=False))
        print(col[col.pair==pair].head(4).round(4).to_string(index=False))


if __name__ == "__main__":
    run()
