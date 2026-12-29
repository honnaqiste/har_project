"""Exploratory screen, always recycle the same 55 slots. No full-bank input."""

from data import DATA, state, run
from system6 import Context, base, svm, dist, write
import numpy as np
from time import perf_counter


def screen(args):
    t, e, refresh = args
    start = perf_counter()
    if not refresh and state(t, e, "screen").exists():
        return
    q = Context(t, e)
    Y, G = q.labels()
    D = base(q)
    out = {}
    with np.load(DATA / f"{t}_train_extra.npz") as bank:
        for k in bank.files:
            du = dist(*q.split(bank[k]))
            out[k] = svm(0.7 * D + 0.3 * du, Y, G)
    write(q, "screen", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(screen)
