"""Optional headless interaction checks on the offline files."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import os
import csv
import json

root = Path(__file__).resolve().parents[1]


def main():
    with sync_playwright() as client:
        exe = Path(
            os.environ.get(
                "HAR_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            )
        )
        browser = client.chromium.launch(
            headless=True, executable_path=str(exe) if exe.exists() else None
        )
        tab = browser.new_page(viewport={"width": 1330, "height": 960})
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.goto((root / "EXPLORE.html").as_uri())
        tab.wait_for_selector("#matrix button", timeout=3000)

        def shot(k):
            if "HAR_SHOT" in os.environ:
                tab.screenshot(path=str(Path(os.environ["HAR_SHOT"]) / f"{k}.png"))

        shot("desk")
        db = list(csv.DictReader((root / "results/summary.csv").open()))
        total = 0
        for route in ["raw3", "bridge"]:
            tab.select_option("#source", route)
            for split in ["cv", "review"]:
                tab.select_option("#split", split)
                for k in tab.locator("#model option").evaluate_all(
                    "(nodes)=>nodes.map(r=>r.value)"
                ):
                    tab.select_option("#model", k)
                    row = next(
                        d
                        for d in db
                        if d["track"] == route and d["split"] == split and d["model"] == k
                    )
                    actual = tab.locator("#stats b").all_text_contents()
                    assert actual[:3] == [
                        f"{float(row['acc']) * 100:.2f}%",
                        f"{float(row['person']) * 100:.2f}%",
                        f"{row['errors']} / {int(row['n']):,}",
                    ], (route, split, k, actual)
                    assert sum(
                        int(t)
                        for t in tab.locator("#matrix button").all_text_contents()
                        if t != "·"
                    ) == int(row["n"])
                    total += 1
        tab.select_option("#source", "raw3")
        tab.select_option("#split", "cv")
        tab.select_option("#model", "Final")
        tab.locator('#matrix button[data-key="22"]').click()
        assert "54 窗" in tab.inner_text("#cell")
        tab.click("#next")
        assert "2 / 6" in tab.inner_text("#page")
        tab.click("#clear")
        tab.select_option("#filter", "gain")
        assert "181 窗" in tab.inner_text("#hint")
        tab.select_option("#filter", "loss")
        assert "53 窗" in tab.inner_text("#hint")
        tab.locator('#bars button[data-sub="16"]').click()
        assert "18 / 301" in tab.inner_text("#stats")
        tab.click("#all")
        tab.select_option("#base", "FlatAlign")
        tab.select_option("#split", "review")
        assert "-6" in tab.inner_text("#stats")
        tab.set_viewport_size({"width": 390, "height": 844})
        assert tab.evaluate("document.body.scrollWidth<=window.innerWidth")
        shot("mobile")
        tab.goto((root / "REPORT.html").as_uri())
        tab.emulate_media(media="print")
        tab.evaluate("document.fonts.ready")
        gaps = tab.evaluate(
            """() => Array.from(document.querySelectorAll('section')).map(s => Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))"""
        )
        assert len(gaps) == 16 and min(gaps) >= 10
        assert (
            tab.evaluate("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
            and not errors
        ), errors
        print(
            json.dumps(
                dict(
                    dashboard_metrics=total,
                    viewport=390,
                    report_pages=len(gaps),
                    gaps=gaps,
                    errors=errors,
                )
            )
        )
        browser.close()


if __name__ == "__main__":
    main()
