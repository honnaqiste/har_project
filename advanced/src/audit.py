"""Small independent read-only audit using only Python's standard library."""

from pathlib import Path
import csv
import gzip
import math
from hashlib import sha256

R = Path(__file__).resolve().parents[1] / "results"


def rows(file):
    p = R / file
    with (gzip.open if p.suffix == ".gz" else open)(p, "rt", encoding="utf8", newline="") as f:
        yield from csv.DictReader(f)


def verify():
    # The publication copy omits one terminal space in the original local protocol.
    data = R.parent / "validation"
    raw = gzip.decompress((data / "PROTOCOL.original.md.gz").read_bytes())
    docs = R.parent / "docs"
    for line in (data / "protocol.sha256").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        path = docs / Path(name).name
        blob = raw if path.name == "PROTOCOL.md" else path.read_bytes()
        assert sha256(blob).hexdigest() == digest, name
    assert (
        b"\n".join(x.rstrip() for x in raw.splitlines()) + b"\n"
        == (docs / "PROTOCOL.md").read_bytes()
    )
    ref = {
        (r["track"], r["split"], int(r["row"])): r
        for r in rows("evidence/windows.csv.gz")
        if r["split"] in ("cv", "review") and r["track"] != "uci"
    }
    m = {}
    for r in rows("calibration/windows.csv.gz"):
        key = r["track"], r["split"], int(r["row"])
        a = ref.pop(key)
        assert all(
            int(float(a[k])) == int(r[j])
            for k, j in [("y", "y"), ("subject", "subject"), ("Flex_Far", "pred")]
        )
        m.setdefault(key[:2], []).append(r)
    assert not ref and sum(map(len, m.values())) == 18135
    n = 0
    for p in rows("calibration/policy.csv"):
        d = m[p["track"], p["split"]]
        e = [
            r["pred"] != r["y"]
            for r in d
            if p["target"] == "100" or r[p["method"] + "_keep" + p["target"]] == "1"
        ]
        assert (
            len(e) == int(p["kept"])
            and sum(e) == int(p["errors"])
            and math.isclose(sum(e) / len(e), float(p["risk"]))
        )
        assert len(d) - len(e) == int(p["caught"]) + int(p["deferred_correct"])
        n += 1
    assert n == 80
    for p in rows("calibration/isolation.csv"):
        a, b, c = [set(p[k].split()) for k in ("fitted", "calibrating", "evaluating")]
        assert not (a & b or a & c or b & c) and len(a | b | c) == (30 if p["outer"] == "0" else 21)
    shared = [a for a in rows("matched/shared5.csv") if a["split"] == "review"]
    assert len(shared) == 26 and sum(r["eligible"] == "1" for r in shared) == 25
    assert (
        sum(int(float(r["Flex_Far"])) == int(r["y"]) for r in shared if r["eligible"] == "1") == 23
    )
    stress = list(rows("stress/windows.csv.gz"))
    assert len(stress) == 6191
    assert all(
        r["clean_Flex_Far"] == p["pred"] and r["row"] == p["row"]
        for r, p in zip(stress, m["raw3", "cv"])
    )
    for b in rows("factorial/summary.csv"):
        i = [p for p in rows("factorial/windows.csv.gz") if p["track"] == b["track"]]
        assert len(i) == int(b["n"]) and sum(
            p["y"] != p[b["view"] + "_" + b["kernel"]] for p in i
        ) == int(b["errors"])
    print(
        "18,135 matching decisions / 80 policies / 26 legacy cases / 16 feature-kernel cells / stress baseline OK"
    )


if __name__ == "__main__":
    verify()
