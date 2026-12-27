"""Test fresh features for every released window and fresh inference for each historical check."""

from serve7 import vector, Predictor, NAMES
from paths import SPARE, unpack, pack, FREE
from prepare import ROOT, RES, DATA
from data import state
from micro import raw
from system6 import substitute
import numpy as np
import pandas as pd
from time import perf_counter


def run():
    rows = []
    for t in ["raw3", "bridge"]:
        predictor = Predictor(t)
        with np.load(state(t, "0", "locomotion")) as d, np.load(state(t, "0", "locked")) as z:
            scores = substitute(d["p"], z["Far"])
        for s in ["train", "test"]:
            w = raw(t, s)
            x = np.vstack([vector(w[i : i + 160]) for i in range(0, len(w), 160)])
            with (
                np.load(DATA / f"{t}_{s}_still.npz") as u,
                np.load(DATA / f"{t}_{s}_probes.npz") as d,
            ):
                extra = np.column_stack([u["Flex"], d["dStep2"]])
            q = np.load(DATA / f"{t}_{s}_Q.npy")
            error = abs(x - pack(q, extra)).max(0)
            assert x.shape == (len(w), 561) and error.max() < 1.0e-9
            v = unpack(x)
            y = abs(v[:, FREE] - q[:, FREE]).max()
            assert y < 1e-10
            sample = pd.read_csv(RES / f"{t}_{s}_mapping.csv")
            sample["Flex561"] = sample.Q561
            sample.loc[SPARE, "Flex561"] = NAMES
            sample["max_abs_error"] = error
            sample.to_csv(RES / f"{t}_{s}_columns.csv", index=False)
            result = dict(
                track=t, split=s, n=len(w), ncol=x.shape[1], max_delta=error.max(), recovery=y
            )
            if s == "test":
                start = perf_counter()
                p = np.vstack([predictor.scores(x[i : i + 128]) for i in range(0, len(x), 128)])
                print(
                    t,
                    "batch latency per window, ms",
                    round(1000 * (perf_counter() - start) / len(x), 3),
                    flush=True,
                )
                result.update(
                    agreement=sum(p.argmax(1) == scores.argmax(1)),
                    max_score_difference=abs(p - scores).max(),
                )
                assert result["agreement"] == len(x)
                df = pd.read_csv(DATA / f"{t}_test.csv")
                ids = df.groupby("y").head(1).sort_values("y").index
                assert len(ids) == 6
                np.save(ROOT / "examples" / f"{t}_windows.npy", w[ids])
                np.savetxt(ROOT / "examples" / f"{t}_window.csv", w[ids[0]], delimiter=",")
                np.savetxt(ROOT / "examples" / f"{t}_vector.csv", x[ids[:1]], delimiter=",")
                df.loc[ids, ["row", "subject", "y"]].assign(prediction=p[ids].argmax(1) + 1).to_csv(
                    ROOT / "examples" / f"{t}_labels.csv", index=False
                )
                pd.DataFrame(p, columns=["score" + str(i) for i in range(1, 7)]).to_csv(
                    RES / f"{t}_replay.csv", index=False
                )
                assert np.array_equal(
                    predictor.predict(vector(w[ids][::-1].copy())), p[ids][::-1].argmax(1) + 1
                )
            print(result, flush=True)
            rows.append(result)
    pd.DataFrame(rows).to_csv(RES / "replay.csv", index=False)


if __name__ == "__main__":
    run()
