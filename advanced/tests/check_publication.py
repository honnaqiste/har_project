"""Read-only checks for the published figures, tables and chapter (stdlib only)."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile
import argparse
import csv
import gzip
import math
import re
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
REPORTS = ROOT / "reports"


def rows(name):
    filename = ROOT / "results" / name
    with (gzip.open if filename.suffix == ".gz" else open)(
        filename, "rt", encoding="utf8", newline=""
    ) as fp:
        yield from csv.DictReader(fp)


def nodes(name, tag):
    yield from ET.parse(FIG / name).iter("{http://www.w3.org/2000/svg}" + tag)


def texts(name):
    return [n.text for n in nodes(name, "text")]


def editions():
    mapping = re.findall(
        r"^\| (\d+) \| (—|\d+) \| .*?\(\.\./figures/([^\)]+)\)",
        (ROOT / "docs/FIGURES.md").read_text(encoding="utf8"),
        re.M,
    )
    assert len(mapping) == 20
    assert sorted(f[2] for f in mapping) == sorted(p.name for p in FIG.glob("*.svg"))
    for idx, (edition, length) in enumerate([("REPORT", 20), ("TEAM", 7)]):
        md = (REPORTS / f"{edition}.md").read_text(encoding="utf8")
        html = (REPORTS / f"{edition}.html").read_text(encoding="utf8")
        figures = re.findall(r"^!\[(.+?)\]\(\.\./figures/(.+?)\)\n\n图 (\d+)　(.+)$", md, re.M)
        assert len(figures) == length
        assert [(i, name) for _, name, i, _ in figures] == [
            (r[idx], r[2]) for r in mapping if r[idx] != "—"
        ]
        for j, (alt, name, no, caption) in enumerate(figures, 1):
            assert no == str(j) and alt == caption
            src = (FIG / name).read_text(encoding="utf8")
            assert html.count(src) == 1 and f"<figcaption><b>图 {no}</b>" in html, name
            root = ET.fromstring(src)
            assert root.attrib["role"] == "img" and root.attrib["aria-label"]
            assert len(texts(name)) > 0 and not list(nodes(name, "image"))
        if edition == "TEAM":
            return [r[1] for r in figures]


def word(names, folder):
    with ZipFile(REPORTS / "TEAM.docx") as z:
        assert z.testzip() is None
        root = ET.fromstring(z.read("word/document.xml"))
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        drawings = list(
            root.iter(
                "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr"
            )
        )
        assert [d.attrib["title"] for d in drawings] == names
        assert len(list(root.iter(ns + "tbl"))) == 3
        assert len(list(root.iter(ns + "footnoteReference"))) == 6
        if folder:
            embedded = {z.read(n) for n in z.namelist() if n.startswith("word/media/")}
            assert embedded == {(folder / Path(n).with_suffix(".png")).read_bytes() for n in names}


def confusion():
    # Reconstruct all 72 counts without importing the plotting implementation.
    cm = {"LGB": [0] * 36, "Flex_Far": [0] * 36}
    for r in rows("evidence/windows.csv.gz"):
        if (r["track"], r["split"]) == ("raw3", "cv"):
            for model, counts in cm.items():
                counts[6 * (int(r["y"]) - 1) + int(r[model]) - 1] += 1
    actual = [int(t) for t in texts("09_matrix.svg") if t.isdecimal()]
    assert actual == cm["LGB"] + cm["Flex_Far"]
    assert sum(cm["Flex_Far"]) == 6191


def deferrals():
    # Derive a bar's length from the printed tick positions instead of assuming
    # that the widest bar means 100% or using the chart's own scale function.
    name = "15_coverage.svg"
    points = {t.text: float(t.attrib["x"]) for t in nodes(name, "text") if t.text.isdecimal()}
    data = sorted(
        [
            r
            for r in rows("calibration/policy_class.csv")
            if (r["track"], r["split"], r["method"], r["target"]) == ("raw3", "cv", "branch", "95")
        ],
        key=lambda r: int(r["label"]),
    )
    rects = [n for n in nodes(name, "rect") if float(n.attrib["height"]) == 18]
    assert len(data) == 6 and len(rects) == 12
    totals = [0, 0]
    for i, r in enumerate(data):
        n = int(r["n"])
        d = n - int(r["kept"])
        right = int(r["deferred_correct"])
        assert f"{100 * d / n:.2f}%" in texts(name)
        assert f"{d:,} / {n:,}" in texts(name)
        for j, count in enumerate([d - right, right]):
            bar = float(rects[2 * i + j].attrib["width"])
            pct = bar / (points["15"] - points["0"]) * 15
            assert math.isclose(pct, 100 * count / n, abs_tol=0.0001), (r, pct)
            totals[j] += count
    assert totals == [42, 224]


def failures():
    grouped = defaultdict(lambda: defaultdict(list))
    for r in rows("stress/people.csv"):
        if r["group"] == "dead":
            grouped[r["model"]][r["subject"]].append(float(r["macro_f1"]))
    text = (REPORTS / "REPORT.md").read_text(encoding="utf8")
    for model, people in grouped.items():
        assert len(people) == 21 and all(len(scores) == 6 for scores in people.values())
        worst = min(mean(scores) for scores in people.values())
        label = "LightGBM" if model == "LGB" else model
        assert re.search(
            rf"^\| {label} \| .+ \| {re.escape(f'{100 * worst:.2f}%')} \|$", text, re.M
        ), model
    assert len(grouped) == 3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--png", type=Path, help="Optional directory of released PNGs for binary comparison"
    )
    args = p.parse_args()
    word(editions(), args.png)
    confusion()
    deferrals()
    failures()
    print(
        "Verified 20 figures, 7 chapter illustrations, Word tables and notes, 72 confusion cells, six deferral bars and three worst-subject scores."
    )
