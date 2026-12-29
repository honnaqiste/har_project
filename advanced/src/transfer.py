"""Post hoc stress test: reuse the clean training-only rule, no fitting on corrupted signals."""

from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from calibrate import apply, measures, ece, losses
from stress import scenarios


def run(root):
    c = root / "calibration"
    a = json.loads((c / "parameters.json").read_text())["raw3"]
    m = pd.read_csv(c / "windows.csv.gz").query("track=='raw3' and split=='cv'").sort_values("row")
    rows = []
    with np.load(root / "stress" / "scores.npz", allow_pickle=False) as z:
        for name, group, *_ in scenarios():
            v = z[name]
            assert v.shape == (6191, 6) and np.array_equal(m.row, np.arange(1, len(v) + 1))
            for method in ["temp", "branch"]:
                proba = np.zeros_like(v)
                keep = np.zeros(len(v), bool)
                for f in a:
                    if f == "0":
                        continue
                    i = m.fold.values == int(f)
                    p = apply(v[i], a[f])
                    proba[i] = p["Temp" if method == "temp" else "BranchMix"]
                    keep[i] = measures(p)[method] >= a[f]["limits"][method]["95"]
                if name == "clean":
                    np.testing.assert_array_equal(keep, m[method + "_keep95"].values)
                    np.testing.assert_array_equal(v.argmax(1) + 1, m.pred.values)
                conf = proba.max(1)
                err = v.argmax(1) + 1 != m.y.values
                rows.append(
                    dict(
                        scenario=name,
                        group=group,
                        rule=method,
                        n=len(err),
                        errors=err.sum(),
                        kept=keep.sum(),
                        accepted_errors=err[keep].sum(),
                        high_wrong=(err & (conf >= 0.99)).sum(),
                        ece=ece(conf, err)[0],
                        nll=losses(proba, m.y.values).mean(),
                        mean_conf=conf.mean(),
                    )
                )
    d = root / "transfer"
    d.mkdir(exist_ok=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(d / "detail.csv", index=False)
    g = detail.drop(columns="scenario").groupby(["group", "rule"], sort=False).mean().reset_index()
    g["coverage"] = g.kept / g.n
    g["risk"] = g.accepted_errors / g.kept
    g["original_risk"] = g.errors / g.n
    g.to_csv(d / "summary.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
