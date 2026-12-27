"""Post-lock mechanism checks on development only. No import from model selection."""

from time import perf_counter
from system6 import Context, dist, svm, write
from core import balance
from resample import features, train_data
from data import run, state
from domain import inner_margins
from micro import PLACE
from tune import PROFILES
from collections import defaultdict


def fit(job):
    t, e, refresh = job
    assert e in ["1", "2", "3", "4", "5"]
    if not refresh and state(t, e, "knock").exists():
        return
    start = perf_counter()
    c = Context(t, e, "Q")
    m, _ = inner_margins(c)
    bad = m[:, 2] * (1 - 2 * c.Y) < 0
    old = m[:, 0] * (1 - 2 * c.Y) < 0
    blocks = defaultdict(list)
    q = features(c.s[c.test], c.v[c.test][:, PLACE])
    for mode in ["base", "hybrid"]:
        s, d, y, g, hit = train_data(c, mode, bad)
        prior = train_data(c, mode, old)[-1]
        x = features(s, d)
        for kind in ["Split", "Quiet"]:
            hard = mode == "base" or kind == "Split"
            ww = balance(y, g)
            a = ww * (1 + hit) if hard else ww
            b = ww * (1 + prior) if hard else ww
            a = a / a.mean()
            b = b / b.mean()
            p = PROFILES[kind]

            def metric(lo, hi):
                out = 0.0
                for i in range(lo, hi):
                    if p[i]:
                        out += p[i] * dist(x[i], q[i])
                return out

            core = metric(0, 3)
            delta = dist(x[3], q[3])
            inc = p[3] * delta + metric(4, 5)
            local = metric(5, 6)
            D = core + inc + local

            def model(d, w=a):
                return svm(d, y, g, 5, 0.05, w=w)

            base = model(D)
            blocks["FullCheck"].append(base)
            blocks["NoNew"].append(model(core / sum(p[:3])))
            blocks["OldOnly"].append(model(core / sum(p[:3]), b))
            blocks["NoIncrement"].append(model((core + local) / (1 - p[3] - p[4])))
            blocks["NoExtraGyro"].append(model(core + sum(p[3:5]) * delta + local))
            blocks["NoLocal"].append(model((core + inc) / (1 - p[5])) if p[5] else base)
            blocks["NoHard"].append(model(D, ww) if hard else base)
            if mode == "base":
                blocks["NoShift"].append(base)
                blocks["NoShift"].append(base if kind == "Split" else model(D, ww))
            del D, core, delta, inc, local
    out = {name: sum(q) / 4 for name, q in blocks.items()}
    assert all(len(q) == 4 for q in blocks.values())
    write(c, "knock", out)
    print(t, e, round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    run(fit)
