"""Optional headless PDF and PNG output. Uses an existing Chromium installation."""

import os
import shutil
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright


def browser(p):
    chrome = os.environ.get("HAR_CHROME") or next(
        (
            str(x)
            for x in [
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                shutil.which("google-chrome"),
                shutil.which("chromium"),
            ]
            if x and Path(x).exists()
        ),
        None,
    )
    return p.chromium.launch(headless=True, executable_path=chrome)


def render(reports, files):
    with sync_playwright() as pw:
        b = browser(pw)
        page = b.new_page()
        page.emulate_media(media="print")
        for key in files:
            page.goto((reports / (key + ".html")).resolve().as_uri())
            page.evaluate("document.fonts.ready")
            defects = page.evaluate("""() => [...document.querySelectorAll('.page')].flatMap((p,i)=>{
                const b=p.querySelector('main').getBoundingClientRect(),f=p.querySelector('footer').getBoundingClientRect()
                const h=p.getBoundingClientRect()
                let errors=[]
                const pageNo=p.querySelector('footer b');
                if(pageNo.getBoundingClientRect().height>1.5*parseFloat(getComputedStyle(pageNo).lineHeight))errors.push([i+1,'page number wraps'])
                if(b.bottom>f.top-7) errors.push([i+1,'bottom',b.bottom-f.top])
                if(p.scrollWidth>p.clientWidth+1)errors.push([i+1,'width',p.scrollWidth-p.clientWidth])
                return errors
            })""")
            if defects:
                print(key, "OVERFLOW", defects)
            page.pdf(
                path=str(reports / (key + ".pdf")),
                print_background=True,
                prefer_css_page_size=True,
                tagged=True,
                outline=True,
            )
        b.close()


def rasterize(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        b = browser(pw)
        page = b.new_page(viewport={"width": 1000, "height": 800}, device_scale_factor=2)
        for f in sorted(folder.glob("*.svg")):
            page.set_content("<style>body{margin:0}</style>" + f.read_text(encoding="utf8"))
            e = page.evaluate("""() => {
              const svg=document.querySelector('svg'),s=svg.getBoundingClientRect();
              let bad=[],prev=[]
              for (let t of svg.querySelectorAll('text')){
                let r=t.getBoundingClientRect();
                if(r.left<s.left || r.right>s.right ||r.top<s.top||r.bottom>s.bottom) bad.push([t.textContent,'outside'])
                for (let [a,v] of prev)if(Math.min(a.right,r.right)-Math.max(a.left,r.left)>2 && Math.min(a.bottom,r.bottom)-Math.max(a.top,r.top)>3)bad.push([t.textContent,v])
                prev.push([r,t.textContent])
              }
              return bad
            }""")
            if e:
                print(f.name, e)
            page.locator("svg").screenshot(path=out / (f.stem + ".png"))
        b.close()


if __name__ == "__main__":
    rasterize(Path(sys.argv[1]), Path(sys.argv[2]))
