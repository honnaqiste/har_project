"""On a new checkout, compare a fresh fold against the released row-level predictions."""

from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from routes import job as motion
from external import job as static
from base import job as control
from still import build
from angles import build as angles
from system6 import substitute
from data import state


def main():
    ref = Path(sys.argv[1]).resolve()
    assert ref != HERE
    for t in ["raw3", "bridge"]:
        angles(t)
        build(t, "train")
        e = "s6"
        src = pd.read_csv(ref / "results" / f"{t}_loso_windows.csv")
        motion((t, e))
        static((t, e))
        control((t, e, "one"))
        control((t, e, "ref"))
        with (
            np.load(state(t, e, "locked")) as a,
            np.load(state(t, e, "locomotion")) as b,
            np.load(state(t, e, "one")) as c,
            np.load(state(t, e, "ref")) as d,
        ):
            j = a["index"]
            v = src.iloc[j]
            assert set(v.subject) == {6}
            h = substitute(b["p"], a["Far"]).argmax(1) + 1
            for k, z in [("QSmooth", c["QSmooth"]), ("Quartet", d["Quartet"]), ("Flex", h)]:
                assert np.array_equal(z, v[k])
                print(
                    t,
                    "S6",
                    k,
                    len(v),
                    "agreements",
                    int((z == v[k]).sum()),
                    "errors",
                    int((z != v.y).sum()),
                    flush=True,
                )


if __name__ == "__main__":
    main()
