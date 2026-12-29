"""Input recovery and audit of row identity for secondary diagnostic outputs."""

import numpy as np
import pandas as pd
from prepare import RES, DATA
from spectrum import recover
from micro import restore
from paths import unpack, pack


def checks():
    rows = []
    events = []
    for t in ["raw3", "bridge"]:
        for part in ["train", "test"]:
            base = np.load(DATA / f"{t}_{part}.npy")
            orig = np.load(DATA / f"{t}_{part}_spec.npy")
            for tag in ["M", "Q", "Flex"]:
                if tag == "Flex":
                    q = np.load(DATA / f"{t}_{part}_Q.npy")
                    with (
                        np.load(DATA / f"{t}_{part}_still.npz") as z,
                        np.load(DATA / f"{t}_{part}_probes.npz") as r,
                    ):
                        x = pack(q, np.column_stack([z["Flex"], r["dStep2"]]))
                    s = restore(unpack(x))
                else:
                    x = np.load(DATA / f"{t}_{part}_{tag}.npy")
                    s = restore(x)
                assert np.isfinite(x).all() and x.shape == base.shape
                err = abs(s - orig).max()
                raw = abs(recover(s) - base).max()
                assert err < 1e-9 and raw < 1e-9
                rows.append(
                    dict(
                        track=t,
                        part=part,
                        method=tag + "561",
                        n=len(s),
                        width=s.shape[1],
                        reconstruction=err,
                        original_error=raw,
                    )
                )
        cv = pd.read_csv(RES / f"{t}_cv_windows.csv")
        for name, summary in [
            ("screen", "probe"),
            ("stride", "stride"),
            ("subjects", "subjects"),
            ("sensors", "sensors"),
            ("refine", "refine"),
            ("angles_cv", "angles_cv"),
            ("stillcv", "stillcv"),
            ("panel", "panel"),
            ("strength", "strength"),
        ]:
            m = pd.read_csv(RES / f"{t}_{name}.csv")
            d = pd.read_csv(RES / f"{summary}_scores.csv")
            d = d[d.track == t].copy()
            if summary == "probe":
                d["model"] = d.branch + d.block
            if "recipe" in d:
                d["model"] = d.recipe
            assert set(d.model) == set(m.columns)
            for x in d.itertuples():
                y = cv.y.values
                mask = (
                    (y < 4)
                    if name == "stride" or (name == "screen" and x.model.startswith("d"))
                    else np.isin(y, [4, 5])
                )
                if name in ["panel", "strength"]:
                    mask = np.ones(len(m), bool)
                assert x.errors == sum(mask & (y != m[x.model].values))
            events.append(
                dict(track=t, table=name, models=len(d), windows=len(m), predictions=m.size)
            )
    pd.DataFrame(rows).to_csv(RES / "input_check.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(events).to_string(index=False))
    pd.DataFrame(events).to_csv(RES / "screen_check.csv", index=False)


if __name__ == "__main__":
    checks()
