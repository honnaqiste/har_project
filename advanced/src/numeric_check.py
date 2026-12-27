"""Recreate paired, calibration and stress summaries in temporary storage."""

import tempfile
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import calibrate
import factorial
import transfer

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def checkcsv(a, b):
    pd.testing.assert_frame_equal(
        pd.read_csv(a), pd.read_csv(b), check_dtype=False, rtol=1e-6, atol=2e-8
    )


def main():
    with tempfile.TemporaryDirectory() as path:
        tmp = Path(path)
        for d in ["factorial", "stress"]:
            (tmp / d).mkdir()
        factorial.summarize(pd.read_csv(R / "factorial/windows.csv.gz"), tmp / "factorial")
        calibrate.run(R / "scores", tmp / "calibration", R / "evidence/windows.csv.gz")
        shutil.copy(R / "stress/scores.npz", tmp / "stress")
        transfer.run(tmp)
        for d in ["calibration", "factorial", "transfer"]:
            for f in (tmp / d).glob("*.csv*"):
                checkcsv(f, R / d / f.name)

        def flatten(d):
            if isinstance(d, dict):
                return [n for k in sorted(d) for n in flatten(d[k])]
            return np.ravel(d).tolist()

        def cfg(t):
            return flatten(json.loads((t / "calibration/parameters.json").read_text()))

        np.testing.assert_allclose(cfg(tmp), cfg(R), atol=2e-6, rtol=1e-5)
    checkcsv(R / "cost/predictions.csv", R / "cost_repeat/predictions.csv")
    runs = [pd.read_csv(R / d / "timings.csv") for d in ("cost", "cost_repeat")]
    pd.testing.assert_frame_equal(runs[0].iloc[:, :7], runs[1].iloc[:, :7])
    for df in runs:
        single = (
            df[df.batch == 1].pivot(
                index=["repeat", "trial", "rows"], columns="model", values="total_ns"
            )
            / 1e6
        )
        diff = single.Flex_Far - single.FlexRBF
        print(f"Paired delay: {diff.median():.3f} ms, {sum(diff > 0)}/{len(diff)} slower")
    print("Verified factorial, calibration, selective response and clean-to-stress transfer.")


if __name__ == "__main__":
    main()
