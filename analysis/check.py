"""Sanity checks on saved outputs. No model fitting."""
import argparse
from common import np, pd, GROUP, FEATURES, IDS, LABEL, OUT, load, score
from sklearn.metrics import confusion_matrix


def r(name):
    return pd.read_csv(OUT / (name + ".csv"))


def check(full=False):
    if not __debug__:
        raise RuntimeError("Run check.py without -O to enable all checks.")
    x, y, s = load("train")
    t, u, v = load("test")
    f = r("subject_folds")
    assert len(f)==21 and f.fold.nunique()==5 and f.subject.is_unique
    assert set(f.subject)==set(s) and not set(s) & set(v) and f.windows.sum()==len(s)
    assert len(r("pairs")) == 16
    if full:
        assert len(r("activity_features")) == 6*561
        assert len(r("pair_features")) == 16*561
        assert len(r("subject_means")) == 21*6
    assert r("svm_window_contrasts")["wrong"].sum() == r("svm_errors").n_bad.sum()
    a = r("variation")
    assert np.allclose(a.within_rms**2+a.between_rms**2, a.total_rms**2)
    assert np.allclose((a.between_rms/a.total_rms)**2, a.between_share)
    pred = r("predictions")
    assert np.array_equal(pred.true, u) and np.array_equal(pred.subject, v)
    assert np.array_equal(pred.test_row, np.arange(len(u))+1)
    all_cm = r("confusions")
    models = r("baselines")
    assert len(models)==5 and len(all_cm)==360
    for row in models.itertuples():
        p = pred[row.model].values
        cm = confusion_matrix(u, p, labels=IDS)
        saved = all_cm[(all_cm.model==row.model) & (all_cm.source=="rerun")]
        assert np.array_equal(cm, saved["count"].to_numpy().reshape(6,6))
        assert np.allclose(cm/cm.sum(1)[:,None], saved.rate.to_numpy().reshape(6,6))
        repo = all_cm[(all_cm.model==row.model) & (all_cm.source=="repository")]
        orig = repo["count"].to_numpy().reshape(6, 6)
        assert np.array_equal(cm.sum(axis=1), orig.sum(axis=1))
        assert abs(orig.trace()*100/len(u) - row.reported_pct) <= .005
        assert np.array_equal(cm, orig) == row.matrix_matches
        assert row.errors==(u!=p).sum()
        assert all(np.isclose(getattr(row,k),value) for k,value in score(u,p).items())
    assert np.array_equal((pred[models.model.tolist()].values != u[:,None]).sum(1), pred.wrong_models)
    assert r("svm_errors").n_bad.sum()==(u!=pred.SVM).sum()
    keys = ["svm_margin_groups"]
    if full:
        keys.append("svm_margin_features")
    for key in keys:
        shifts = r(key).groupby("pair")["shift"].sum()
        assert np.allclose(shifts,r("svm_margin").set_index("pair").loc[shifts.index,"shift"])
    d = r("feature_importance")
    assert np.array_equal(np.sort(d.id), FEATURES.id)
    assert np.allclose(d.filter(regex=r"^fold_").mean(axis=1), d.perm_mean)
    assert len(r("group_folds"))==5*(len(np.unique(GROUP))+1)
    assert (r("redundant").r.abs() >= .95-1e-9).all()
    folds = r("compression_folds")
    assert len(folds)==70 and folds.iterations.max()<5000
    summary = r("compression")
    for row in summary.itertuples():
        rows = folds[folds.plan==row.plan]
        assert rows.fold.nunique()==5 and np.isclose(rows.macro_f1.mean(),row.macro_f1)
        assert np.isclose(rows.accuracy.mean(),row.accuracy)
    current = r("compression_test")
    assert set(current.plan)==set(summary.plan[summary.final])
    p = r("compression_predictions")
    assert np.array_equal(p.true,u) and np.array_equal(p.full,pred.logistic_regression)
    for row in current.itertuples():
        assert all(np.isclose(getattr(row,k),value) for k,value in score(u,p[row.plan]).items())
    print("OK. Five baseline predictions, confusion matrices, subject folds, score decomposition,")
    print("held-out importance, all 70 compression evaluations and selected test results checked.")
    print("Maximum recorded number of iterations:", folds.iterations.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Also verify regenerated intermediate CSV files.")
    check(full=parser.parse_args().full)
