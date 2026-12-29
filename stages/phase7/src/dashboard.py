"""Offline explorer reconstructed from paired observations and unrounded six-axis signals."""

from pathlib import Path
import base64
import zlib
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "cache"
RES = ROOT / "results"
MODELS = {
    "QSmooth": "六 · QSmooth 单模型",
    "Quartet": "六 · Quartet 最终方案",
    "Flex": "七 · Flex_Far 固定",
    "Nested": "七 · 内层重选",
    "Neutral": "七 · 无静态增量",
    "Mid": "七 · 等人权重",
    "Near": "七 · 近姿态优先",
    "Q": "七 · Quiet 核",
    "S": "七 · Split 核",
    "Compass": "七 · 预设 Compass",
    "OldGait": "七 · 移除新步态",
}


def run():
    from micro import raw

    out = {}
    for t in ["raw3", "bridge"]:
        for k in ["test", "train"]:
            w = raw(t, k)
            m = pd.read_csv(DATA / f"{t}_{k}.csv")
            for s in ["review"] if k == "test" else ["cv", "loso", "hard"]:
                v = pd.read_csv(RES / f"{t}_{s}_windows.csv")
                names = [n for n in MODELS if n in v]
                cols = ["row", "subject", "y", "fold"] + (
                    ["experiment", "start0", "stop0"] if t == "raw3" else ["next_row"]
                )
                sel = v[names].ne(v.y, axis=0).any(axis=1)
                ids = pd.Index(m.row).get_indexer(v.row)
                assert (ids >= 0).all() and np.array_equal(m.subject.values[ids], v.subject)
                signals = {}
                for i in np.flatnonzero(sel):
                    a = np.ascontiguousarray(w[ids[i]], dtype="<f8")
                    signals[str(i)] = base64.b64encode(zlib.compress(a.tobytes(), 6)).decode(
                        "ascii"
                    )
                out[t + s] = dict(
                    rows=v[cols + names].values.tolist(),
                    names=names,
                    count=len(cols),
                    signals=signals,
                )
    code = (
        (ROOT / "src/dashboard.html")
        .read_text()
        .replace("@@DATA@@", json.dumps(out, separators=(",", ":")))
        .replace("@@MAP@@", json.dumps(MODELS, ensure_ascii=False))
    )
    (ROOT / "EXPLORE.html").write_text(code)


if __name__ == "__main__":
    run()
