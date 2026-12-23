"""Subject-held-out importance, selection and standardized PCA.

One set of five folds. Model selection never consults the test labels.
"""
from time import perf_counter
from importlib.metadata import version
import platform
import sys
import warnings
from sklearn.exceptions import ConvergenceWarning
from common import (np, pd, NAMES, FEATURES, GROUP, GROUPS, OUT, ROOT,
                    load, lr as baseline_lr, save, score, StandardScaler)
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


def lr():
    # Some grouped folds reached the repository's iteration cap. Use the same
    # regularization and stopping tolerance, with headroom for convergence.
    return baseline_lr().set_params(max_iter=5000)

# Representative budgets shared by PCA and feature selection.
BUDGETS = [16, 32, 64, 128, 256]
PLANS = (["full", "corr95"] + [f"rank{k}" for k in BUDGETS]
         + [f"pca{k}" for k in BUDGETS] + ["var95", "var99"])


def order_and_prune(z, model):
    """Greedily keep columns in descending standardized weight norm."""
    order = np.argsort(-np.linalg.norm(model.coef_, axis=0), kind="stable")
    corr = np.corrcoef(z.T)
    assert np.isfinite(corr).all()
    greedy, blocked = [], []
    for j in order:
        dup = next((i for i in greedy if abs(corr[i, j]) >= .95), None)
        if dup is None:
            greedy.append(j)
        else:
            blocked.append(dict(removed=j+1, kept=dup+1, r=corr[dup, j]))
    return order, np.array(greedy), blocked


def evaluate(plan, x, y, t, u, fold):
    # Charge every plan for all preprocessing, including the pilot fit for feature selection.
    start = perf_counter()
    sc = StandardScaler()
    z = sc.fit_transform(x)
    pca, cols = None, None
    if plan.startswith(("pca", "var")):
        target = int(plan[3:]) / 100 if plan.startswith("var") else int(plan[3:])
        pca = PCA(n_components=target, svd_solver="full")
        train = pca.fit_transform(z)
    elif plan == "full":
        train = z
    else:
        pilot = lr().fit(z, y)
        if plan == "corr95":
            cols = order_and_prune(z, pilot)[1]
        else:
            cols = np.argsort(-np.linalg.norm(pilot.coef_, axis=0), kind="stable")[:int(plan[4:])]
        train = z[:, cols]
    model = lr().fit(train, y)
    fit_ms = (perf_counter() - start) * 1000

    def transform(a):
        std = sc.transform(a)
        if pca is not None:
            return pca.transform(std)
        return std if cols is None else std[:, cols]

    reduced = transform(t)
    pred = model.predict(reduced)
    times = []
    for _ in range(9):
        start = perf_counter()
        model.predict(transform(t))
        times.append((perf_counter() - start) * 1e6 / len(t))
    row = dict(fold=fold, plan=plan, dim=train.shape[1], iterations=model.n_iter_.max(), **score(u, pred),
               fit_ms=fit_ms, predict_us=np.median(times), train_variance=np.nan,
               val_reconstructed=np.nan)
    if pca is not None:
        row["train_variance"] = pca.explained_variance_ratio_.sum()
        residual = sc.transform(t) - pca.inverse_transform(reduced)
        row["val_reconstructed"] = 1 - np.sum(residual**2)/np.sum(sc.transform(t)**2)
    if plan == "full":
        row.update(train_variance=1., val_reconstructed=1.)
    return row, model, sc, cols, pred


def importance(z, y, val, u, clf, fold):
    """Exact logit updates for linear multinomial LR avoid 561 full matrix products per repeat."""
    rng = np.random.default_rng(42+fold)
    logits = clf.decision_function(val)
    coef = clf.coef_.T
    base = clf.predict(val)
    assert np.array_equal(clf.classes_[logits.argmax(1)], base)
    acc = (u == base).mean()
    f1 = score(u, base)["macro_f1"]
    perms = [rng.permutation(len(u)) for _ in range(5)]

    def drop(part):
        return [acc - (clf.classes_[(logits + part[p] - part).argmax(1)] == u).mean()
                for p in perms]

    per_column = [np.mean(drop(val[:, j, None] * coef[j])) for j in range(val.shape[1])]
    groups = []
    for name in GROUPS + ["重力与夹角联合"]:
        mask = np.isin(GROUP, ["时域重力加速度", "方向夹角"]) if name == "重力与夹角联合" else GROUP == name
        loss = drop(val[:, mask] @ coef[mask])
        ablated = lr().fit(z[:, ~mask], y).predict(val[:, ~mask])
        groups.append(dict(fold=fold, group=name, dim=mask.sum(), perm_acc_drop=np.mean(loss),
                           refit_f1_drop=f1 - score(u, ablated)["macro_f1"],
                           refit_acc_drop=acc - (u == ablated).mean()))
    return per_column, groups


def audit(x, y, model, imp, groups):
    z = StandardScaler().fit_transform(x)
    a, b = np.triu_indices(561, k=1)
    r = np.corrcoef(z.T)[a, b]
    keep = abs(r) >= .95
    pairs = pd.DataFrame(dict(id1=a[keep]+1, id2=b[keep]+1, name1=NAMES[a[keep]],
                              name2=NAMES[b[keep]], r=r[keep]))
    save("correlations", pairs.sort_values("r", key=abs, ascending=False))
    _, selected, blocked = order_and_prune(z, model)
    save("redundant", blocked)
    print("Pairs |r| >= .95", keep.sum(), "columns", len(np.unique(np.r_[a[keep], b[keep]])),
          "near perfect", (abs(r) >= .999999).sum(), "retained", len(selected))
    summary = FEATURES.copy()
    for i, fold in enumerate(imp, 1):
        summary[f"fold_{i}"] = fold
    summary["perm_mean"] = np.mean(imp, 0)
    summary["perm_sd"] = np.std(imp, 0, ddof=1)
    summary["positive_folds"] = (np.array(imp) > 0).sum(0)
    summary["coef_norm"] = np.linalg.norm(model.coef_, axis=0)
    for m in ["SVM", "logistic_regression"]:
        data = pd.read_csv(ROOT/"experiments"/m/f"{m.lower()}_feature_importance.csv")
        data = data.sort_values("feature_id")
        assert np.array_equal(data.feature_id, FEATURES.id) and np.array_equal(data.feature_name, NAMES)
        summary[f"repo_train_{m}"] = data.importance_mean.to_numpy()
    summary = save("feature_importance", summary.sort_values("perm_mean", ascending=False))
    print(summary.head(10)[["id", "name", "perm_mean", "perm_sd", "positive_folds"]].round(5).to_string(index=False))
    g = save("group_folds", groups)
    tab = g.groupby(["group", "dim"]).agg(perm_drop=("perm_acc_drop", "mean"),
              perm_sd=("perm_acc_drop", "std"), refit_acc_drop=("refit_acc_drop", "mean"),
              refit_f1_drop=("refit_f1_drop", "mean"), refit_sd=("refit_f1_drop", "std"),
              positive_folds=("refit_f1_drop", lambda s: (s > 0).sum())).reset_index()
    print(save("group_importance", tab.sort_values("refit_f1_drop", ascending=False)).round(4).to_string(index=False))


def run():
    x, y, s = load("train")
    folds, groups, imp, records, selections = [], [], [], [], []
    for f, (train, val) in enumerate(GroupKFold(5).split(x, y, s), 1):
        assert not set(s[train]) & set(s[val])
        print("Fold", f, "held out", np.unique(s[val]))
        folds.extend(dict(subject=p, fold=f, windows=(s == p).sum()) for p in np.unique(s[val]))
        for plan in PLANS:
            row, clf, sc, cols, _ = evaluate(plan, x[train], y[train], x[val], y[val], f)
            records.append(row)
            if cols is not None:
                selections.extend(dict(fold=f, plan=plan, rank=k, id=j+1, name=NAMES[j])
                                  for k, j in enumerate(cols, 1))
            if plan == "full":
                per_column, g = importance(sc.transform(x[train]), y[train], sc.transform(x[val]),
                                           y[val], clf, f)
                imp.append(per_column)
                groups.extend(g)
    save("subject_folds", folds)
    results = save("compression_folds", records)
    summary = results.groupby("plan", sort=False).agg(
        dim=("dim", "mean"), accuracy=("accuracy", "mean"), accuracy_sd=("accuracy", "std"),
        macro_f1=("macro_f1", "mean"), f1_sd=("macro_f1", "std"), fit_ms=("fit_ms", "median"),
        predict_us=("predict_us", "median"), variance=("train_variance", "mean"),
        reconstructed=("val_reconstructed", "mean")).reset_index()
    # Predefined tolerance within each family, including full as the fallback.
    def choose(prefixes):
        candidates = summary[summary.plan.str.startswith(prefixes) | (summary.plan == "full")]
        near = candidates[candidates.macro_f1 >= candidates.macro_f1.max() - .005]
        return near.sort_values(["dim", "macro_f1"], ascending=[True, False]).iloc[0].plan
    chosen = list(dict.fromkeys(["full", choose(("rank", "corr")), choose(("pca", "var"))]))
    summary["final"] = summary.plan.isin(chosen)
    print(save("compression", summary).round(5).to_string(index=False))
    t, u, v = load("test")
    assert not set(v) & set(s)
    final, predictions = [], pd.DataFrame(dict(test_row=np.arange(1, len(u)+1), subject=v, true=u))
    for plan in chosen:
        row, clf, sc, cols, pred = evaluate(plan, x, y, t, u, "test")
        if plan == "full":
            audit(x, y, clf, imp, groups)
            if (OUT/"predictions.csv").exists():
                assert np.array_equal(pred, pd.read_csv(OUT/"predictions.csv").logistic_regression)
        if cols is not None:
            selections.extend(dict(fold="final", plan=plan, rank=k, id=j+1, name=NAMES[j])
                              for k, j in enumerate(cols, 1))
        final.append(row)
        predictions[plan] = pred
    save("selected_features", selections)
    save("compression_predictions", predictions)
    print(save("compression_test", final).round(5).to_string(index=False))
    save("environment", [dict(python=sys.version.split()[0], platform=platform.platform(),
                              cpu=platform.processor(),
                              **{lib:version(lib) for lib in ["numpy", "pandas", "scipy",
                                 "scikit-learn", "lightgbm", "matplotlib", "threadpoolctl"]})])


if __name__ == "__main__":
    warnings.filterwarnings("error", category=ConvergenceWarning)
    with threadpool_limits(limits=1):
        run()
