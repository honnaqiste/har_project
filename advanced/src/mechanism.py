"""Descriptive signal checks, no thresholds learned, no model selection."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from prepare import DATA
from micro import signal, rms
from serve7 import extra
from sklearn.metrics import roc_auc_score


def run(target):
    out = target / "mechanism"
    out.mkdir(exist_ok=True)
    records = []
    for track in ["raw3", "bridge"]:
        w = np.load(
            DATA / (("" if track == "raw3" else "bridge_") + "windows_train.npy"), mmap_mode="r"
        )
        m = pd.read_csv(DATA / f"{track}_train.csv")
        i = np.isin(m.y, [4, 5])
        x = w[i]
        _, _, _, gv, gh = signal(x)
        table = m.loc[i, ["row", "subject", "y"]].copy()
        table["vertical_rms"] = rms(gv)
        table["horizontal_rms"] = rms(gh)
        table["vertical_rough"] = extra(x)[:, 2]
        table["quiet_ratio"] = extra(x)[:, 5]
        table.to_csv(out / f"{track}.csv", index=False)
        for j, d in table.groupby("subject"):
            for name in list(table)[3:]:
                a = d[d.y == 4][name]
                b = d[d.y == 5][name]
                records.append(
                    dict(
                        track=track,
                        subject=j,
                        measure=name,
                        sit=a.median(),
                        stand=b.median(),
                        sitting=len(a),
                        standing=len(b),
                        auc_standing=roc_auc_score(d.y == 5, d[name]),
                    )
                )
    pd.DataFrame(records).to_csv(out / "paired.csv", index=False)
    u = pd.read_csv(target / "evidence" / "windows.csv.gz")
    s = u.query(
        "track=='raw3' and split=='loso' and subject==6 and experiment==12 and segment_start in [1370,4667]"
    )
    s[
        ["row", "subject", "y", "experiment", "segment_start", "start0", "Quartet", "Flex_Far"]
    ].to_csv(out / "s6.csv", index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
