"""Describe the training data and audit five models on the official test split."""
import re
from itertools import combinations
from common import (np, pd, ROOT, LABEL, IDS, FEATURES, NAMES, load, save, score,
                    StandardScaler, baselines)
from sklearn.metrics import confusion_matrix, roc_auc_score


def compare(x, a, b):
    """Signed standardized mean difference with equal class weights."""
    xa, xb = x[a], x[b]
    pooled = np.sqrt((xa.var(0) + xb.var(0)) / 2)
    return (xa.mean(0) - xb.mean(0)) / np.maximum(1e-12, pooled)


def describe(x, y, s):
    people = np.unique(s)
    z = StandardScaler().fit_transform(x)
    summaries, consistency, centers = [], [], []
    for c in IDS:
        xc = x[y == c]
        means = np.array([z[(y == c) & (s == i)].mean(0) for i in people])
        centers.append(means.mean(0))
        within = np.mean([z[(y == c) & (s == i)].var(0) for i in people], axis=0)
        between = means.var(0)
        total = within + between
        consistency.append(dict(activity=LABEL[c], n=len(xc), subjects=len(people),
                                within_rms=np.sqrt(within.mean()), between_rms=np.sqrt(between.mean()),
                                total_rms=np.sqrt(total.mean()), between_share=between.sum()/total.sum()))
        q = np.quantile(xc, [.25, .5, .75], axis=0)
        summaries.append(FEATURES.assign(activity=LABEL[c], mean=xc.mean(0), sd=xc.std(0, ddof=1),
                                         q25=q[0], median=q[1], q75=q[2],
                                         within_rms_z=np.sqrt(within), between_rms_z=np.sqrt(between)))
    save("activity_features", pd.concat(summaries))
    print(save("variation", consistency).round(4).to_string(index=False))
    diffs, summary = [], []
    for i, j in [(0, 0), *combinations(IDS, 2)]:
        a, b = (y == i, y == j) if i else (y <= 3, y > 3)
        pair = LABEL[i] + "/" + LABEL[j] if i else "动态/静态"
        d = compare(x, a, b)
        delta = np.array([x[a & (s == p)].mean(0) - x[b & (s == p)].mean(0) for p in people])
        agree = (np.sign(delta) == np.sign(d)).sum(0)
        diffs.append(FEATURES.assign(pair=pair, d=d, abs_d=abs(d), agreeing_subjects=agree,
                                    mean_a=x[a].mean(0), mean_b=x[b].mean(0)))
        k = np.argmax(abs(d))
        auc = roc_auc_score(a[a | b], x[a | b, k] * np.sign(d[k]))
        gap = np.sqrt(np.mean((centers[i-1] - centers[j-1])**2)) if i else np.nan
        summary.append(dict(pair=pair, id=k+1, name=NAMES[k], d=d[k], auc=auc,
                            agreeing_subjects=agree[k], centroid_rms=gap))
    save("pair_features", pd.concat(diffs).sort_values(["pair", "abs_d"], ascending=[True, False]))
    print(save("pairs", summary).round(3).to_string(index=False))
    # A long table of subject-specific means supports checks without using subject ID for prediction.
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in FEATURES.id])
    save("subject_means", frame.groupby([s, y]).mean().rename_axis(["subject", "class"]).reset_index())


def reference(name):
    text = (ROOT / "experiments" / name / "notes.md").read_text(encoding="utf-8")
    body = text.split("Confusion matrix")[-1].split("[[")[1].split("]]")[0]
    cm = np.array(re.findall(r"\d+", body), dtype=int).reshape(6, 6)
    reported = float(re.search(r"预测准确率\s*[:：]\s*([\d.]+)%", text)[1])
    assert abs(100 * cm.trace()/cm.sum() - reported) <= .005
    return cm, reported


def rerun(x, y, t, u, v):
    perf, matrices, subjects = [], [], []
    preds = pd.DataFrame(dict(test_row=np.arange(1, len(u)+1), subject=v, true=u))
    for name, model in baselines().items():
        model.fit(x, y)
        p = model.predict(t)
        preds[name] = p
        cm = confusion_matrix(u, p, labels=IDS)
        ref, reported = reference(name)
        assert np.array_equal(cm.sum(1), ref.sum(1))
        for source, m in (("repository", ref), ("rerun", cm)):
            for i in IDS:
                for j in IDS:
                    matrices.append(dict(model=name, source=source, true=i, predicted=j,
                                         count=m[i-1, j-1], rate=m[i-1, j-1]/m[i-1].sum()))
        for person in np.unique(v):
            mask = v == person
            subjects.append(dict(model=name, subject=person, n=mask.sum(),
                                 errors=(u[mask] != p[mask]).sum(), **score(u[mask], p[mask])))
        wrong = p != u
        posture = ((u == 4) & (p == 5)) | ((u == 5) & (p == 4))
        perf.append(dict(model=name, reported_pct=reported, matrix_matches=np.array_equal(cm, ref),
                         **score(u, p), errors=wrong.sum(), sit_stand=posture.sum(),
                         dynamic=((u <= 3) & (p <= 3) & wrong).sum(),
                         cross=((u <= 3) != (p <= 3)).sum()))
    preds["wrong_models"] = (preds[list(m["model"] for m in perf)].to_numpy() != u[:, None]).sum(1)
    save("predictions", preds)
    save("confusions", matrices)
    save("subject_metrics", subjects)
    print(save("baselines", perf).round(5).to_string(index=False))
    print("Errors shared by all models", (preds.wrong_models == 5).sum())
    return preds.SVM.to_numpy()


def errors(x, y, t, u, v, pred):
    """Compare each error with correct windows from the same true class.
    Projections and the displayed feature are defined solely on training data.
    """
    scaler = StandardScaler().fit(x)
    z, test = scaler.transform(x), scaler.transform(t)
    rows, details = [], []
    for a in IDS:
        for b in IDS:
            bad, good = (u == a) & (pred == b), (u == a) & (pred == a)
            if a == b or not bad.any():
                continue
            ca, cb = z[y == a].mean(0), z[y == b].mean(0)
            axis = cb - ca
            position = (test - ca) @ axis / (axis @ axis)
            k = np.argmax(abs(compare(x, y == a, y == b)))
            delta = [np.median(position[bad & (v == i)]) - np.median(position[good & (v == i)])
                     for i in np.unique(v[bad]) if (good & (v == i)).any()]
            rows.append(dict(pair=LABEL[a]+"→"+LABEL[b], n_bad=bad.sum(), n_good=good.sum(),
                             id=k+1, name=NAMES[k], train_true=x[y == a, k].mean(),
                             train_target=x[y == b, k].mean(), good_median=np.median(t[good, k]),
                             bad_median=np.median(t[bad, k]), good_pos=np.median(position[good]),
                             bad_pos=np.median(position[bad]), matched_subjects=len(delta),
                             shift_to_target=sum(d > 0 for d in delta)))
            for i in np.flatnonzero(good | bad):
                details.append(dict(test_row=i+1, subject=v[i], true=a, target=b,
                                    wrong=bool(bad[i]), id=k+1, value=t[i, k], position=position[i]))
    save("svm_window_contrasts", details)
    print(save("svm_errors", rows).sort_values("n_bad", ascending=False).round(3).to_string(index=False))


def main():
    x, y, s = load("train")
    t, u, v = load("test")
    assert not set(s) & set(v)
    assert len(np.unique(np.vstack((x, t)), axis=0)) == len(y) + len(u)
    describe(x, y, s)
    pred = rerun(x, y, t, u, v)
    errors(x, y, t, u, v, pred)


if __name__ == "__main__":
    main()
