"""Shared metrics. Zero-based arrays internally. No window-level iid inference."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import xlogy


def confusion(y, h):
    return np.bincount(y * 6 + h, minlength=36).reshape(6, 6)


def f1(y, h):
    c = confusion(y, h)
    return np.mean(2 * c.diagonal() / np.maximum(c.sum(1) + c.sum(0), 1))


def classify(y, h):
    return dict(acc=np.mean(y == h), f1=f1(y, h), errors=np.sum(y != h))


def mean_f1(y, h, g):
    return np.mean([f1(y[g == s], h[g == s]) for s in np.unique(g)])


def paired(d):
    d = np.asarray(d)
    assert d.ndim == 1 and np.isfinite(d).all()
    boot = np.random.default_rng(2303).choice(d, (10000, len(d)), replace=True).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(
        people=len(d),
        mean=d.mean(),
        low=lo,
        high=hi,
        up=(d > 1e-12).sum(),
        same=(abs(d) <= 1e-12).sum(),
        down=(d < -1e-12).sum(),
    )


def nll(y, p):
    return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()


def bins(y, p, k):
    a = p.max(1)
    idx = np.minimum((a * k).astype(int), k - 1)
    correct = p.argmax(1) == y
    for b in np.unique(idx):
        ix = idx == b
        yield dict(
            bin=b,
            lo=b / k,
            hi=(b + 1) / k,
            n=ix.sum(),
            confidence=a[ix].mean(),
            accuracy=correct[ix].mean(),
        )


def calibration(y, p):
    def ece(k):
        return sum(r["n"] * abs(r["accuracy"] - r["confidence"]) for r in bins(y, p, k)) / len(y)

    return dict(
        nll=nll(y, p),
        brier=np.mean(((np.eye(6)[y] - p) ** 2).sum(1)),
        ece10=ece(10),
        ece5=ece(5),
        ece20=ece(20),
        accuracy=np.mean(p.argmax(1) == y),
        confidence=p.max(1).mean(),
    )


def entropy(p):
    return -xlogy(p, p).sum(-1)


def risk_curve(error, score):
    """Lower score = safer. Tied blocks are uniformly randomly ordered in expectation."""
    _, inv, n = np.unique(score, return_inverse=True, return_counts=True)
    e = np.bincount(inv, weights=error)
    incr = np.repeat(e / n, n)
    return np.cumsum(incr) / np.arange(1, len(error) + 1)


def risks(error, score):
    curve = risk_curve(error, score)
    avg = error.mean()
    both = 0 < avg < 1
    return dict(
        base=avg,
        ap=average_precision_score(error, score) if both else np.nan,
        auc=roc_auc_score(error, score) if both else np.nan,
        aurc=curve.mean(),
        **{
            "risk" + str(c): curve[int(np.ceil(c / 100 * len(score))) - 1]
            for c in (80, 90, 95, 100)
        },
    )


def select(y, h, keep):
    n = len(y)
    a = int(keep.sum())
    e = h != y
    b = int(e[keep].sum())
    return dict(
        n=n,
        accepted=a,
        errors=int(e.sum()),
        accepted_errors=b,
        deferred=n - a,
        coverage=a / n,
        risk=b / a if a else np.nan,
        missed=b / n,
        correct_output=(a - b) / n,
        capture=1 - b / e.sum() if e.sum() else np.nan,
    )
