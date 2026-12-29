"""Offline paired error explorer with six raw traces for prespecified model discrepancies."""

import json
import base64
import zlib
import numpy as np
import pandas as pd
from prepare import DATA, ROOT, RES, TRACKS, joined

NAMES = [
    "VFlat",
    "Spectrum",
    "VNested",
    "QFlat",
    "QSmooth",
    "ABC",
    "B",
    "OldNested",
    "SplitHard",
    "HybridQuietSoft",
    "Quartet",
    "Compact",
    "Nested",
    "Final",
]


def collect(t, s):
    d = pd.read_csv(RES / f"{t}_{s}_windows.csv")
    truth = d.y.to_numpy()
    p = d[NAMES].to_numpy()
    mask = (p != truth[:, None]).any(1)
    phase = "train" if s == "cv" else "test"
    windows = np.load(DATA / f"windows_{phase}.npy") if t == "raw3" else joined(phase)[2]
    meta = ["row", "subject", "y", "fold"] + (
        ["experiment", "start0", "stop0"] if t == "raw3" else ["next_row"]
    )
    assert len(windows) == len(d)
    # Lossless JSON for every available trace. No eval or network access in the viewer.
    data = {}
    for i in np.where(mask)[0]:
        w = np.ascontiguousarray(windows[i], dtype="<f8")
        data[str(i)] = base64.b64encode(zlib.compress(w.tobytes(), 6)).decode("ascii")
    return dict(rows=d[meta + NAMES].values.tolist(), count=len(meta), signals=data)


def dashboard():
    payload = {t + s: collect(t, s) for t in TRACKS for s in ["cv", "review"]}
    body = (
        (ROOT / "src/dashboard.html")
        .read_text()
        .replace("@@DATA@@", json.dumps(payload, separators=(",", ":")))
        .replace("@@NAMES@@", json.dumps(NAMES))
    )
    (ROOT / "EXPLORE.html").write_text(body)


if __name__ == "__main__":
    dashboard()
