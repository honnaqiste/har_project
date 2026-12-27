"""Optional headless export. Requires playwright and a local Chromium or Chrome."""

from playwright.sync_api import sync_playwright
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]


def main():
    with sync_playwright() as p:
        loc = os.environ.get(
            "HAR_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )
        b = p.chromium.launch(headless=True, executable_path=loc if Path(loc).exists() else None)
        a = b.new_page()
        a.goto((ROOT / "REPORT.html").as_uri())
        a.emulate_media(media="print")
        a.evaluate("document.fonts.ready")
        h = a.evaluate(
            """() => Array.from(document.querySelectorAll('section')).map(s => Math.round(s.querySelector('footer').getBoundingClientRect().top-s.querySelector('main').getBoundingClientRect().bottom))"""
        )
        print("bottom gaps (px)", h)
        assert a.evaluate("Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)")
        if min(h) < 10:
            raise ValueError("Text too close to footer")
        a.pdf(
            path=str(ROOT / "REPORT.pdf"),
            print_background=True,
            prefer_css_page_size=True,
            outline=True,
            tagged=True,
        )
        b.close()


if __name__ == "__main__":
    main()
