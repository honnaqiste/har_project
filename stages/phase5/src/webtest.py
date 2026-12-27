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
        checks = []
        for t in ["raw3", "bridge"]:
            page.select_option("#track", t)
            for s in ["cv", "review"]:
                page.select_option("#split", s)
                rows = table(t, s)
                for k in ["Fixed", "Spectrum", "VNested", "VFlat", "sCross"]:
                    page.select_option("#new", k)
                    page.wait_for_function("document.querySelectorAll('#trace svg').length===2")
                    info = page.locator("#kpis b").all_text_contents()
                    count = sum(x[k] != x["y"] for x in rows)
                    assert info[1] == f"{100 * (1 - count / len(rows)):.2f}%"
                    assert int(info[2]) == len(rows)
                    assert int(info[3]) == sum(
                        x[k] == x["y"] and x["Final"] != x["y"] for x in rows
                    )
                    assert int(info[4]) == sum(
                        x[k] != x["y"] and x["Final"] == x["y"] for x in rows
                    )
                    checks.append([t, s, k, count])
                page.select_option("#new", "Spectrum")
                page.select_option("#type", "fix")
                page.wait_for_selector("#trace svg")
                page.click("#next")
                page.click("#prev")
                if s == "review":
                    page.wait_for_selector("#signal:enabled")
                    with page.expect_download() as x:
                        page.click("#signal")
                    file = shots / f"{t}.csv"
                    x.value.save_as(file)
                    a, b0 = [
                        [list(map(float, row)) for row in csv.reader(f.open())]
                        for f in (file, R / "examples" / f"{t}_150x6.csv")
                    ]
                    assert a == b0 and len(a) == 150 and all(len(r) == 6 for r in a)
                with page.expect_download() as y:
                    page.click("#csv")
                y.value.save_as(shots / "table.csv")
                with (shots / "table.csv").open() as out:
                    assert len(list(csv.DictReader(out))) == sum(
                        x["Spectrum"] == x["y"] and x["Final"] != x["y"] for x in rows
                    )
                page.select_option("#type", "any")
        page.click("#reset")
        page.select_option("#person", "14")
        page.select_option("#act", "1")
        page.wait_for_selector("#trace svg")
        assert "S14" in page.inner_text("#example")
        page.select_option("#new", "Final")
        page.select_option("#type", "fix")
        assert page.locator("#signal").is_disabled()
        page.click("#reset")
        page.set_viewport_size({"width": 390, "height": 844})
        page.wait_for_selector("#trace svg")
        page.screenshot(path=shots / "mobile.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.goto((R / "REPORT.html").as_uri())
        page.emulate_media(media="print")
        page.evaluate("document.fonts.ready")
        gaps = page.evaluate(
            """() => Array.from(document.querySelectorAll('section')).map(s=>Math.floor(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))"""
        )
        assert len(gaps) == 17 and min(gaps) >= 10
        assert page.evaluate("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        assert not errors and not external, (errors, external)
        (R / "validation" / "offline.json").write_text(
            json.dumps(
                dict(
                    checks=checks,
                    desktop=True,
                    mobile=True,
                    downloads=True,
                    external_requests=external,
                    js_errors=errors,
                    gaps=gaps,
                ),
                indent=2,
            )
        )
        print("Offline explorer, paired scores, exports and report passed.", len(checks), min(gaps))
        b.close()


if __name__ == "__main__":
    main()
