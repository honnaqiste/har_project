"""Protocol ABC, factorial ablations, scales and disrupted controls."""

from time import perf_counter
import numpy as np
from data import run, state
from system6 import Context, substitute, base, dist, svm, write
from micro import PLACE


def test(args):
    t, e, refresh = args
    if not refresh and state(t, e, "first").exists():
        return
    start = perf_counter()
    z = Context(t, e)
    root = z.route()
    Y, G = z.labels()
    D = base(z)
    out = {"Rebuilt": svm(D, Y, G)}
    Z = z.v[:, PLACE]
    views = {k: dist(*z.split(x)) for k, x in zip("ABC", np.split(Z, [12, 28], axis=1))}

    def calc(k, d, weight=0.30):
        out[k] = svm((1 - weight) * D + weight * d, Y, G)

    for group in ["A", "B", "C", "AB", "AC", "BC", "ABC"]:
        calc(group, sum(views[k] for k in group) / len(group))
    if len(e) == 1:
        for k, v in z.controls().items():
            ix = "B" if k.startswith("T") else k[-1]
            d = dist(*z.split(v))
            calc(k, (sum(views[j] for j in "ABC" if j != ix) + d) / 3)
            calc("Only" + k, d)
        for k, d in {
            **views,
            "AB": (views["A"] + views["B"]) / 2,
            "ABC": sum(views.values()) / 3,
        }.items():
            for w in [0.1, 0.6, 1.0]:
                calc(k + str(int(w * 100)), d, w)
        del views
        del D
        Q = base(z, False)
        for k, v in zip("ABC", np.split(Z, [12, 28], axis=1)):
            w = dist(*z.split(v, rotate=False))
            if k == "A":
                J = w
            else:
                J += w
        out["NoRot"] = svm(0.7 * Q + 0.1 * J, z.Y, z.G)
        out["NoRotOld"] = svm(Q, z.Y, z.G)
    assert np.array_equal(root.argmax(1), substitute(root, out["Rebuilt"]).argmax(1))
    write(z, "first", out)
    print(
        t,
        e,
        round(perf_counter() - start, 1),
        {
            k: int((substitute(root, v).argmax(1) != z.y[z.test]).sum())
            for k, v in out.items()
            if k in ("Rebuilt", "A", "B", "C", "AB", "ABC")
        },
        flush=True,
    )


if __name__ == "__main__":
    run(test)
