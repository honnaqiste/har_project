"""Optional acceptance test of the offline explorer in a separate headless Chrome."""

from pathlib import Path
import os
import csv
import json
from playwright.sync_api import sync_playwright

R = Path(__file__).resolve().parents[1]


def table(t, s):
    with (R / "results" / f"{t}_{s}_windows.csv").open() as f:
        return list(csv.DictReader(f))


def main():
    with sync_playwright() as api:
        ch = Path(
            os.environ.get(
                "HAR_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            )
        )
        b = api.chromium.launch(headless=True, executable_path=str(ch) if ch.exists() else None)
        page = b.new_page(viewport={"width": 1300, "height": 990})
        errors = []
        external = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda r: external.append(r.url) if r.url.startswith("http") else None)
        page.goto((R / "EXPLORE.html").as_uri())
        page.wait_for_selector("#trace svg", timeout=10000)
        shots = Path(os.environ.get("SCRATCH", R / "cache"))
        shots.mkdir(exist_ok=True)
        page.screenshot(path=shots / "desktop.png", full_page=True)
        from math import sqrt
        from statistics import mean, pstdev

        checks = []

        def test_kpis(rows, key):
            aa, bb, fi, hu, bo = [
                sum(x)
                for x in zip(
                    *[
                        (
                            a["Spectrum"] == a["y"],
                            a[key] == a["y"],
                            a[key] == a["y"] != a["Spectrum"],
                            a[key] != a["y"] == a["Spectrum"],
                            a[key] != a["y"] and a["Spectrum"] != a["y"],
                        )
                        for a in rows
                    ]
                )
            ]
            n = len(rows)
            expect = [
                f"{100 * aa / n:.2f}%",
                f"{100 * bb / n:.2f}%",
                f"{n - bb} / {n}",
                str(fi),
                str(hu),
                str(bo),
            ]
            v = page.locator("#kpis b").all_text_contents()
            assert v == expect, (key, expect, v)
            return n - bb

        values = page.locator("#new option").evaluate_all("list=>list.map(x=>x.value)")
        assert len(values) == 14
        diffs = []
        for t in ["raw3", "bridge"]:
            page.select_option("#track", t)
            for s in ["cv", "review"]:
                page.select_option("#split", s)
                page.select_option("#act", "0")
                page.select_option("#type", "any")
                rows = table(t, s)
                for k in values:
                    page.select_option("#new", k)
                    checks.append([t, s, k, test_kpis(rows, k)])
                page.select_option("#new", "Quartet")
                page.select_option("#act", "7")
                sub = [a for a in rows if a["y"] in ["4", "5"]]
                test_kpis(sub, "Quartet")
                page.select_option("#type", "fix")
                page.wait_for_selector("#signal:enabled")
                assert page.locator("#micro svg").count() == 2
                assert page.locator("#trace svg").count() == 2
                page.click("#next")
                page.click("#prev")
                page.wait_for_selector("#signal:enabled")
                with page.expect_download() as down:
                    page.click("#signal")
                raw = shots / f"{t}_{s}.csv"
                down.value.save_as(raw)

                def parse(path):
                    with open(path) as fp:
                        return [list(map(float, line)) for line in csv.reader(fp)]

                w = parse(raw)
                assert len(w) == 150 and all(len(a) == 6 for a in w)
                if s == "review":
                    assert w == parse(R / "examples" / f"{t}_150x6.csv")
                u = [mean(row[j] for row in w) for j in range(3)]
                h = sqrt(sum(x * x for x in u))
                g = [sum(a[i + 3] * u[i] for i in range(3)) / h for a in w]
                vals = [pstdev(g[k : k + 25]) for k in range(0, 150, 25)] + [
                    mean(abs(g[i] - g[i - k]) for i in range(k, 150)) / pstdev(g)
                    for k in (1, 5, 15)
                ]
                diff = max(
                    abs(a - v)
                    for a, v in zip(vals, page.evaluate("window.checkMicro"), strict=True)
                )
                assert diff < 1e-11
                diffs.append(diff)
                with page.expect_download() as down:
                    page.click("#csv")
                down.value.save_as(shots / "table.csv")
                with (shots / "table.csv").open() as out:
                    actual = list(csv.DictReader(out))
                fixes = [x for x in sub if x["Quartet"] == x["y"] != x["Spectrum"]]
                assert [a["row"] for a in actual] == [a["row"] for a in fixes]
                page.select_option("#type", "hurt")
                page.wait_for_selector("#signal:enabled")
        page.click("#reset")
        page.locator("#people button").first.click()
        rows = table("raw3", "cv")
        test_kpis(
            [r for r in rows if r["subject"] == page.locator("#person").input_value()], "Quartet"
        )
        page.click("#reset")
        page.wait_for_selector("#signal:enabled")
        sizes = []
        for width in [1300, 768, 390]:
            page.set_viewport_size({"width": width, "height": 920})
            page.wait_for_timeout(180)
            scroll = page.evaluate("document.documentElement.scrollWidth")
            sizes.append([width, scroll])
            if width == 390:
                page.screenshot(path=shots / "mobile.png", full_page=True)
        result = dict(
            kpi_tables=len(checks),
            datasets=checks,
            maximum_signal_error=max(diffs),
            widths=sizes,
            page_errors=errors,
            external=external,
        )
        print(result["kpi_tables"], max(diffs), sizes, errors, external)
        assert not errors and not external and all(w >= s for w, s in sizes)
        (R / "validation/offline.json").write_text(json.dumps(result, indent=2))
        b.close()


if __name__ == "__main__":
    main()
