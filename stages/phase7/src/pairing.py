"""Post-hoc time matching audit. Only 21 development people; never read by the training code."""

from zipfile import ZipFile
from scipy.ndimage import median_filter
import numpy as np
import pandas as pd
from prepare import ROOT, DATA, RES, read
from micro import raw
from probes import low
from time import perf_counter


def normalized(w):
    x = w - w.mean(1, keepdims=True)
    y = x.reshape(len(x), 150, 2, 3)
    return (
        (y / np.maximum(np.sqrt((y**2).sum((1, 3), keepdims=True)), 1e-12))
        .reshape(len(x), -1)
        .astype("f")
    )


def main():
    st = perf_counter()
    a = pd.read_csv(RES / "annotations.csv")
    m = pd.read_csv(DATA / "bridge_train.csv")
    r = pd.read_csv(DATA / "raw3_train.csv")
    b = raw("bridge", "train")
    lookup = []
    with ZipFile(ROOT / "inputs" / "uci341.zip") as z:
        for g, q in m.groupby("subject"):
            h = a[(a.subject == g) & (a.y <= 6)]
            u = {}
            for exp in h.experiment.unique():
                x = np.column_stack(
                    [read(z, f"RawData/{k}_exp{exp:02d}_user{g:02d}.txt") for k in ["acc", "gyro"]]
                )
                y = low(median_filter(x[None, :, :], size=(1, 3, 1), mode="reflect"), 20)[0]
                u[exp] = (x, y)
            for kind, p in q.groupby("y"):
                ids = []
                vals = []
                for w in h[h.y == kind].itertuples():
                    e = w.experiment
                    start = max(w.start - 80, 0)
                    end = min(w.end + 80, len(u[e][0]))
                    if end - start < 150:
                        continue
                    v = np.lib.stride_tricks.sliding_window_view(u[e][1][start:end], 150, axis=0)
                    vals.append(normalized(v.transpose(0, 2, 1)))
                    ids.extend((e, t, w.start, w.end) for t in range(start, end - 149))
                ref = np.vstack(vals)
                corr = normalized(b[p.index]) @ ref.T * 0.5
                cand = np.array(ids)
                for jj, ix in enumerate(p.index):
                    i = corr[jj].argmax()
                    e, t, begin, end = cand[i]
                    other = (cand[:, 0] != e) | (abs(cand[:, 1] - t) > 15)
                    score = corr[jj, i]
                    gap = score - corr[jj, other].max()
                    x, y = (v[t : t + 150] for v in u[e])
                    a1 = b[ix]

                    def rm(u, j):
                        return np.sqrt(np.mean((u[:, j] - a1[:, j]) ** 2))

                    def cor(u):
                        return (normalized(u[None]) @ normalized(a1[None]).T * 0.5).item()

                    rsub = r[(r.subject == g) & (r.experiment == e) & (r.y == kind)]
                    k = (rsub.start0 - t).abs().idxmin()
                    lookup.append(
                        dict(
                            index=ix,
                            subject=g,
                            y=kind,
                            row=m.row[ix],
                            exp=e,
                            start=t,
                            edge=min(t - begin, end - t - 150),
                            score=score,
                            gap=gap,
                            uncorrected=cor(x),
                            acc_raw=rm(x, slice(3)),
                            acc_filt=rm(y, slice(3)),
                            gyro_raw=rm(x, slice(3, 6)),
                            gyro_filt=rm(y, slice(3, 6)),
                            rawrow=r.row[k],
                            offset=r.start0[k] - t,
                        )
                    )
    v = pd.DataFrame(lookup).sort_values("index").reset_index(drop=True)
    assert np.array_equal(v["index"], np.arange(len(m)))
    v["credible"] = (v.score >= 0.8) & (v.gap > 0.05)
    v.to_csv(RES / "alignment.csv", index=False)
    print(
        v.groupby("y").agg(
            n=("score", "size"),
            credible=("credible", "sum"),
            med=("score", "median"),
            before=("uncorrected", "median"),
            outside=("edge", lambda z: sum(z < 0)),
        )
    )
    print(
        v.loc[v.credible, ["acc_raw", "acc_filt", "gyro_raw", "gyro_filt"]].median(),
        round(perf_counter() - st, 1),
    )


if __name__ == "__main__":
    main()
