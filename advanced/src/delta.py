import numpy as np
from micro import div, rms, signal, temporal


def delta(w, lags=(1, 5, 15)):
    u, *xs = signal(w)
    out = {}
    for k in lags:
        for s, z in zip(["av", "ah", "gv", "gh"], xs):
            a = z[:, k:] - z[:, :-k]
            n = np.linalg.norm(a, axis=2)
            out[f"D.{k}.{s}.floor"] = np.quantile(n, 0.25, axis=1)
            out[f"D.{k}.{s}.mass"] = div(np.median(n, axis=1), rms(a))
            out[f"D.{k}.{s}.depth"] = div(n.mean(1), rms(z))
    out.update({k: x for k, x in temporal(w).items() if k.startswith("B.")})
    for j in [0, 2, 3]:
        out["R." + ["av", "ah", "gv", "gh"][j]] = rms(xs[j])
    assert len(out) == 55
    return np.column_stack(list(out.values())), list(out)
