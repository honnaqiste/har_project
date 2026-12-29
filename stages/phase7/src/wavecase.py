"""Extract example waveforms. Matched signals are diagnostic only."""

import pandas as pd
import numpy as np
from zipfile import ZipFile
from prepare import ROOT, RES, read
from micro import raw


def run():
    p = pd.read_csv(RES / "paired_sources.csv")
    r = p[(p.y == 2) & (p.subject == 6) & p.close & (p.cv_bridge_Quartet != p.y)].iloc[0]
    with ZipFile(ROOT / "inputs/uci341.zip") as z:
        a = np.column_stack(
            [
                read(z, f"RawData/{k}_exp{r.exp:02d}_user{r.subject:02d}.txt")
                for k in ["acc", "gyro"]
            ]
        )[r.start : r.start + 150]
    b = raw("bridge", "train")[r["index"]]
    df = pd.DataFrame(
        np.column_stack((a, b)),
        columns=[
            t + "_" + k for t in ("raw", "bridge") for k in ["ax", "ay", "az", "gx", "gy", "gz"]
        ],
    )
    df["row"] = r.row
    df["time"] = np.arange(150) / 50
    df.to_csv(RES / "wave.csv", index=False)
    print("wave", r.row, r.start, r.exp, r.score, a[:, 3].mean(), b[:, 3].mean())


if __name__ == "__main__":
    run()
