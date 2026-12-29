import numpy as np
from scipy.special import softmax
from sklearn.svm import SVC
from core import balance


def predict_gram(K, Q, y, g, c=5):
    w = balance(y, g)
    n = len(np.unique(y))
    K = np.asarray(K, dtype="float64", order="C")
    s = []
    for j in range(n if n > 2 else 1):
        model = SVC(C=c, kernel="precomputed", tol=0.001, cache_size=80).fit(
            K, y == j, sample_weight=w
        )
        s.append(Q[:, model.support_] @ model.dual_coef_[0] + model.intercept_[0])
    if n == 2:
        s += [-s[0]]
    return softmax(2 * np.stack(s, axis=1), axis=1)
