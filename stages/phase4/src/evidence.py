"""Eligibility, tilt and error diagnostics drawn from fixed scores."""

import json
import numpy as np
import pandas as pd
from prepare import DATA, RES
from advance import weight
from evaluate import save


def main():
    records = []
    for track in ["raw3", "bridge"]:
        for split in ["cv", "review"]:
            data = RES / f"{track}_{split}_windows.csv"
            if not data.exists():
                continue
            df = pd.read_csv(data)
            x = np.load(DATA / f"{track}_{'train' if split == 'cv' else 'test'}.npy")
            d = json.loads((RES / f"{track}_gate_{split}.json").read_text())
            w = np.zeros(len(df))
            for k in df.fold.unique():
                a = df.fold == k
                w[a] = weight(x[a], d[str(k)])[:, 0]
            df["gate"] = w
            df["gravity_x"] = x[:, 40]
            df["gyro_mad_x"] = x[:, 126]
            save(
                df[["row", "subject", "fold", "y", "gravity_x", "gyro_mad_x", "gate"]],
                f"{track}_{split}_mechanism",
            )
            for name, cond in [("near", w <= 0), ("between", (w > 0) & (w < 1)), ("far", w >= 1)]:
                b = df[cond & (df.y < 4)]
                records.append(
                    dict(
                        track=track,
                        split=split,
                        group=name,
                        n=len(b),
                        people=b.subject.nunique(),
                        **{
                            k: (b.y != b[k]).sum()
                            for k in ["LGB", "FlatAlign", "Pitch", "AugStable", "Final"]
                        },
                    )
                )
    save(pd.DataFrame(records), "gate_by_group")


if __name__ == "__main__":
    main()
