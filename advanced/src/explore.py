"""Build a self-contained HAR evidence viewer from the published row ledgers.

The browser receives only numeric records and short model names. All charts and
downloads are recomputed locally. No raw sensor archive or external JS is needed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from pathlib import Path

METADATA = [
    "track",
    "split",
    "row",
    "subject",
    "y",
    "fold",
    "experiment",
    "segment_start",
    "segment_end",
    "start0",
    "stop0",
    "offset_index",
    "next_row",
]
KEYS = ["row", "subject", "y", "fold"]
LINEAGE = KEYS + [
    "SVM",
    "Soft",
    "wrong_models",
    "eligible",
    "bridge_LGB",
    "bridge_Quartet",
    "bridge_Flex_Far",
]
CALIBRATION = (
    KEYS
    + ["pred", "raw_conf", "temp_conf", "gap", "branch_conf"]
    + [
        f"{method}_keep{level}"
        for method in ("raw", "temp", "gap", "branch")
        for level in (90, 95, 98, 99)
    ]
)


def ledger(path: Path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def numeric(record, names):
    values = []
    for name in names:
        raw = record[name]
        if raw in ("", "NA", "nan"):
            values.append(None)
            continue
        x = float(raw)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite {name} for row {record['row']}")
        values.append(int(x) if x.is_integer() else x)
    return values


def observations(evidence: Path, calibration: Path | None):
    batches = {}
    labels = {}
    flex_predictions = {}
    for r in ledger(evidence / "windows.csv.gz"):
        track, split = r["track"], r["split"]
        if track not in ("uci", "bridge", "raw3") or split not in (
            "cv",
            "loso",
            "review",
            "hard",
        ):
            raise ValueError(f"Unsupported partition {track} {split}")
        batch = track + "." + split
        if batch not in batches:
            models = [k for k in r if k not in METADATA and r[k] not in ("", "nan", "NA")]
            if len(models) < 2 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", k) for k in models):
                raise ValueError(f"Invalid model columns {batch} {models}")
            extra = {
                "uci": [],
                "bridge": ["next_row"],
                "raw3": ["experiment", "start0", "stop0"],
            }[track]
            batches[batch] = {
                "fields": KEYS + extra + models,
                "models": models,
                "rows": [],
            }
            labels[batch] = {}
        pack = batches[batch]
        row = numeric(r, pack["fields"])
        if row[0] in labels[batch] or row[2] not in range(1, 7):
            raise ValueError(f"Duplicate key or bad label {batch} {row[:4]}")
        if any(k not in range(1, 7) for k in row[-len(pack["models"]) :]):
            raise ValueError(f"Expected all predictions {batch} {row[:4]}")
        labels[batch][row[0]] = row[1:3]
        pack["rows"].append(row)
        if track != "uci" and split in ("cv", "review"):
            flex_predictions[batch, row[0]] = int(r["Flex_Far"])
    paths = [(evidence / "lineage.csv.gz", "lineage", LINEAGE)]
    if calibration is not None:
        paths.append((calibration / "windows.csv.gz", "calibration", CALIBRATION))
    for path, kind, names in paths:
        covered = {}
        for r in ledger(path):
            key = ("uci" if kind == "lineage" else r["track"]) + "." + r["split"]
            if r["split"] not in {"cv", "review"}:
                continue
            row = numeric(r, names)
            mapped = covered.setdefault(key, set())
            if row[0] in mapped or labels[key].get(row[0]) != row[1:3]:
                raise ValueError(f"Misaligned {kind} {key} {row[:4]}")
            if kind == "lineage" and (
                row[7] not in (0, 1) or bool(row[7]) != (row[-1] in range(1, 7))
            ):
                raise ValueError(f"Missing bridge status {key} {row[0]}")
            if kind == "calibration":
                if row[4] != flex_predictions[key, row[0]] or any(t not in (0, 1) for t in row[9:]):
                    raise ValueError(f"Bad calibrated prediction {key} {row[0]}")
                if not all(0 <= k <= 1.0000001 for k in row[5:9]):
                    raise ValueError(f"Bad confidence {key} {row[0]}")
            mapped.add(row[0])
            batches.setdefault(kind + "." + key, {"fields": names, "rows": []})["rows"].append(row)
        if not covered or any(rows != labels[key].keys() for key, rows in covered.items()):
            raise ValueError(f"Incomplete {kind} ledger")
    with (evidence / "pairs.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["track"] + "." + r["split"]
            batch = batches[key]
            if len(batch["rows"]) != int(r["n"]):
                raise ValueError(f"Paired sample size mismatch for {key}")
            if not r["low_pp"] or not r["high_pp"]:
                # No bootstrap interval for historical or three-person diagnostics.
                continue
            cols = ["delta_pp", "low_pp", "high_pp", "f1_pp", "f1_low_pp", "f1_high_pp"]
            batch.setdefault("intervals", {})[r["base"] + "/" + r["model"]] = numeric(r, cols)
    return batches


def main():
    ap = argparse.ArgumentParser(description="由配对账本、同起点账本和校准结果生成离线查看器")
    ap.add_argument("--evidence", type=Path, required=True)
    ap.add_argument("--calibration", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = observations(args.evidence, args.calibration)
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
    if page.count("@@DATA@@") != 1:
        raise ValueError("Expected a single data marker")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page.replace("@@DATA@@", payload), encoding="utf-8")
    print("Built", args.out, {k: len(v["rows"]) for k, v in data.items()})


if __name__ == "__main__":
    main()
