"""Post-hoc sensitivity of FROZEN out-of-person labels; no refitting or smoothing."""

import argparse
import json
from itertools import groupby
from pathlib import Path

if __package__:
    from .evidence import ROOT, check, content, decode, encoded, group, score, sha
else:
    from evidence import ROOT, check, content, decode, encoded, group, score, sha


def segments(rows):
    """Audit all time anchors against the [start,end) sampling convention."""
    attrs = ("subject", "experiment", "segment_start", "segment_end", "y")
    blocks = group(rows, *attrs)
    for (_, exp), sample in group(rows, "subject", "experiment").items():
        limits = sorted({(int(r["segment_start"]), int(r["segment_end"])) for r in sample})
        check(all(a[1] <= b[0] for a, b in zip(limits, limits[1:])), ("overlapping segments", exp))
        for phase in range(2):
            times = sorted(int(r["start0"]) for r in sample if int(r["offset_index"]) % 2 == phase)
            check(all(b - a >= 150 for a, b in zip(times, times[1:])), ("non-disjoint starts", exp))
    for key, sample in blocks.items():
        a, b = map(int, key[2:4])
        check(
            [int(r["start0"]) for r in sample] == list(range(a, b - 149, 75)),
            ("incomplete window grid", key),
        )
        check([int(r["offset_index"]) for r in sample] == list(range(len(sample))), "wrong offset")
        check(all(int(r["stop0"]) == int(r["start0"]) + 150 for r in sample), "wrong length")
    return blocks


def analyze(windows, report):
    sensitivity, details, totals = [], [], []
    for t in ("raw3", "bridge"):
        for split in ("cv", "loso"):
            rows = windows[t, split]
            fields = dict(track=t, split=split)
            methods = (["LGB"] if split == "cv" else []) + ["Quartet", "Flex_Far", "Nested7"]
            subsets = [("all", "all", rows)]
            for sid in sorted(set(r["subject"] for r in rows), key=int):
                subsets.append(("omit", sid, [r for r in rows if r["subject"] != sid]))
            if t == "raw3":
                blocks = segments(rows)
                for phase in range(2):
                    subsets.append(
                        (
                            "offset",
                            str(phase),
                            [r for r in rows if int(r["offset_index"]) % 2 == phase],
                        )
                    )
                for model in methods:
                    scores = []
                    for (sid, exp, start, end, y), sample in blocks.items():
                        flags = [r[model] != r["y"] for r in sample]
                        runs = [len(list(g)) for wrong, g in groupby(flags) if wrong]
                        n, e = len(sample), sum(flags)
                        scores.append(
                            dict(
                                **fields,
                                model=model,
                                subject=sid,
                                experiment=exp,
                                segment_start=start,
                                segment_end=end,
                                y=y,
                                n=n,
                                errors=e,
                                acc=1 - e / n,
                                runs=len(runs),
                                longest=max(runs, default=0),
                            )
                        )
                    details.extend(scores)
                    totals.append(
                        dict(
                            **fields,
                            model=model,
                            windows=len(rows),
                            errors=sum(r["errors"] for r in scores),
                            segments=len(scores),
                            affected=sum(r["errors"] > 0 for r in scores),
                            all_wrong=sum(r["errors"] == r["n"] for r in scores),
                            equal_segment_acc=sum(r["acc"] for r in scores) / len(scores),
                            wrong_runs=sum(r["runs"] for r in scores),
                            longest=max(r["longest"] for r in scores),
                        )
                    )
            for kind, level, subset in subsets:
                baseline = score(subset, "Quartet")["errors"]
                for model in methods:
                    measured = score(subset, model)
                    sensitivity.append(
                        dict(
                            **fields,
                            kind=kind,
                            level=level,
                            model=model,
                            subjects=len(set(r["subject"] for r in subset)),
                            saved_vs_quartet=baseline - measured["errors"],
                            **measured,
                        )
                    )
    report("subsets.csv", sensitivity)
    report("segments.csv", details)
    report("summary.csv", totals)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence", type=Path, default=ROOT / "results" / "evidence")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sensitivity")
    ap.add_argument("--replay", action="store_true", help="read only, compare all values")
    a = ap.parse_args()
    if not a.replay:
        a.out.mkdir(parents=True, exist_ok=True)
        check(not any(a.out.iterdir()), "use an empty output folder")
    data = content(a.evidence / "windows.csv.gz")
    cert = json.loads((a.evidence / "inputs.json").read_text(encoding="utf-8"))["sha256"]
    check(sha(data) == cert["windows.csv.gz"], "input changed")

    def report(name, rows):
        path = a.out / name
        if a.replay:
            check(path.read_bytes() == encoded(rows), "changed " + name)
        else:
            path.write_bytes(encoded(rows))
        print(name, len(rows))

    analyze(group(decode(data), "track", "split"), report)


if __name__ == "__main__":
    main()
