"""Single-window predictions. Use a fitted model folder and its own training calibration."""

import json
import argparse
from pathlib import Path
import numpy as np
from serve7 import Predictor, vector, LABELS
from calibrate import apply, measures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", choices=["raw3", "bridge"], default="raw3")
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--parameters", type=Path, required=True)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--window", type=Path)
    inputs.add_argument("--vector", type=Path)
    p.add_argument("--target", type=int, choices=[90, 95, 98, 99, 100], default=100)
    p.add_argument("--method", choices=["temp", "branch"], default="temp")
    a = p.parse_args()
    u = np.loadtxt(a.window or a.vector, delimiter=",", ndmin=2)
    if not np.isfinite(u).all():
        p.error("nonfinite record")
    if a.window:
        if u.shape != (150, 6):
            p.error("expected 150 rows x 6 channels")
        if (u == 0).all(0).any():
            p.error("zero channel: no reliable normal-path prediction")
        x = vector(u)
    else:
        if u.shape != (1, 561):
            p.error("expected exactly one Flex561 row")
        x = u
    raw = Predictor(a.track, a.models).scores(x)
    config = json.loads(a.parameters.read_text())[a.track]["0"]
    prob = apply(raw, config)
    h = int(raw[0].argmax())
    conf = float(measures(prob)[a.method][0])
    cut = 0 if a.target == 100 else config["limits"][a.method][str(a.target)]
    print(
        json.dumps(
            dict(
                source=a.track,
                label=h + 1,
                activity=LABELS[h],
                calibrator=a.method,
                confidence=conf,
                target=a.target,
                threshold=cut,
                accept=bool(conf >= cut),
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
