"""Non-hierarchical multiclass models, no routing even in training."""

from time import perf_counter
import numpy as np
from sklearn.svm import SVC
from data import run, state
from alternate import modified
from system6 import Context
from core import balance, standard
from micro import PLACE
from spectrum import SLOTS


def fit(job):
    t, e, refresh = job
    path = state(t, e, "singles")
    if path.exists() and not refresh:
        return
    start = perf_counter()
    c = Context(t, e, "Q")
    a = modified(c.s[c.tr], c.rot[np.flatnonzero(c.tr)])
    old = np.vstack((c.s[c.tr], a))
    a[:, PLACE] = c.v[c.tr][:, PLACE]
    q = np.vstack((c.v[c.tr], a))
    U = standard(old, c.s[c.va])
    V = standard(q, c.v[c.va])
    D = [x[:, PLACE[:36]] for x in V]
    J = [x[:, np.arange(36) % 12 >= 6] for x in D]
    S = [x[:, SLOTS] for x in U]
    y, g = [np.tile(z[c.tr], 2) for z in [c.y, c.g]]
    out = {}

    def learn(k, gamma, C, parts):
        def design(i):
            return np.ascontiguousarray(
                np.column_stack([b[i] * np.sqrt(w / b[i].shape[1]) for w, b in parts])
            )

        x = design(0)
        u = design(1)
        h = SVC(C=C, kernel="rbf", gamma=gamma, cache_size=240).fit(
            x, y, sample_weight=balance(y, g)
        )
        out[k] = h.predict(u) + 1

    learn("SOne", 0.35, 5, [(1, U)])
    learn("QOne", 0.35, 5, [(1, V)])
    learn("QWeight", 0.35, 5, [(0.80, V), (0.20, J)])
    learn("QJoint", 0.35, 5, [(0.70, U), (0.15, D), (0.15, J)])
    learn("QSpec", 0.35, 5, [(0.63, U), (0.17, S), (0.1, D), (0.10, J)])
    learn("QSmooth", 0.10, 10, [(0.63, U), (0.17, S), (0.10, D), (0.10, J)])
    learn("QBright", 0.20, 5, [(0.80, V), (0.20, J)])
    np.savez(path, index=c.test, **out)
    print(
        t,
        e,
        round(perf_counter() - start, 1),
        [int((z != c.y[c.test] + 1).sum()) for z in out.values()],
        flush=True,
    )


if __name__ == "__main__":
    run(fit)
