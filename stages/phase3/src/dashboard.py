"""Build a single-file offline explorer. Numeric payload from the saved predictions only."""

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def read(k):
    return pd.read_csv(ROOT / "results" / (k + ".csv"))


def packed(z):
    return json.loads(z.to_json(orient="records", double_precision=10))


def build():
    m = read("raw3_windows")
    s = read("stress_cases")
    k = read("stress_alarms")
    rec = read("recovery")
    cls = read("stress_classes")
    o = {}
    for split in ["cv", "review"]:
        part = m[m.split == split]
        group = {}
        group["cases"] = packed(s[s.split == split])
        group["alarms"] = packed(k[k.split == split])
        group["rec"] = packed(rec[rec.split == split])
        group["classrec"] = packed(cls[cls.split == split])
        group["models"] = packed(read("models").query('track=="raw3" and split==@split'))
        group["combos"] = packed(read("subsets").query('track=="raw3" and split==@split'))
        group["cal"] = packed(read("reliability").query('track=="raw3" and split==@split'))
        group["calibrators"] = packed(read("calibration").query('track=="raw3" and split==@split'))
        group["people"] = packed(
            read("cal_people").query('track=="raw3" and split==@split and method=="Temp"')
        )
        keys = [
            "row",
            "subject",
            "y",
            "h_Soft",
            "votes",
            "temp_conf",
            "s_Gap",
            "experiment",
            "start0",
        ]
        keys += [c for c in part.columns if c.startswith("k_")]
        group["keys"] = keys
        group["windows"] = part[keys].to_numpy().round(9).tolist()
        o[split] = group
    template = (ROOT / "src" / "dashboard.html").read_text(encoding="utf8")
    (ROOT / "EXPLORE.html").write_text(
        template.replace(
            "/*PAYLOAD*/", json.dumps(o, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    build()
