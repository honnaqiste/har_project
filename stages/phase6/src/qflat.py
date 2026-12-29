"""Direct six-way one-versus-rest control using a single Q561 kernel."""

from data import run, state
from system6 import Context
from core import standard
from plain import flat
from alternate import modified
from micro import PLACE
import numpy as np


def test(args):
    t, e, refresh = args
    if state(t, e, "qflat").exists() and not refresh:
        return
    c = Context(t, e, "Q")
    i = np.flatnonzero(c.tr)
    a = modified(c.s[i], c.rot[i])
    a[:, PLACE] = c.v[i][:, PLACE]
    out = flat(*standard(np.vstack((c.v[i], a)), c.v[c.va]), np.tile(c.y[i], 2), np.tile(c.g[i], 2))
    np.savez(state(t, e, "qflat"), index=c.test, QFlat=out)
    print(t, e, int((c.y[c.va] != out.argmax(1)).sum()), flush=True)


if __name__ == "__main__":
    run(test)
