"""Offline dashboard acceptance with an isolated headless Chromium."""

import csv
import os
import math
import statistics as st
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

R = Path(__file__).resolve().parents[1]


def calc(w):
    norm = lambda v: math.hypot(*v)

    def sub(x, y):
        return [a - b for a, b in zip(x, y)]

    def diff(z, h=1):
        return [sub(x, y) for x, y in zip(z[h:], z)]

    def col(a, f):
        return [f(x) for x in zip(*a)]

    def div(a, b):
        return a / max(b, 1e-12)

    def quiet(z):
        p = sorted(norm(col(z[i : i + 15], st.pstdev)) for i in range(0, len(z) - 14, 5))
        return st.mean(p[: len(p) // 2])

    avg = col(w, st.mean)
    axis = [v / norm(avg[:3]) for v in avg[:3]]
    v = [[] for _ in range(4)]
    for a in w:
        b = sub(a, avg)
        for k in range(2):
            u = b[k * 3 : k * 3 + 3]
            d = sum(i * j for i, j in zip(axis, u))
            v[2 * k].append([d])
            v[2 * k + 1].append(sub(u, [q * d for q in axis]))

    def mag(z):
        return st.mean(map(norm, z))

    x = [div(mag(diff(z)), mag(z)) for z in v]
    return (
        x
        + [div(x[2], x[3])]
        + [
            div(div(quiet(diff(v[2], i)), quiet(diff(v[3], i))), div(quiet(v[2]), quiet(v[3])))
            for i in (1, 5)
        ]
    )


def run():
    dest = Path(os.environ.get("SCRATCH", R / "cache"))
    dest.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        loc = os.environ.get(
            "HAR_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )
        b = p.chromium.launch(headless=True, executable_path=loc if Path(loc).exists() else None)
        a = b.new_page(viewport={"width": 1360, "height": 970})
        errors = []
        network = []
        a.on("pageerror", lambda x: errors.append(str(x)))
        a.on("request", lambda x: network.append(x.url) if x.url.startswith("http") else None)
        a.goto((R / "EXPLORE.html").as_uri())
        a.wait_for_selector("#signal:enabled")
        a.screenshot(path=dest / "desk.png", full_page=True)
        tot = downloads = 0
        absmax = 0

        def verify(d, k):
            nonlocal tot
            x = [v["y"] != v["Quartet"] for v in d]
            y = [v["y"] != v[k] for v in d]
            n = len(d)
            sh = sum(u and v for u, v in zip(x, y))
            expect = [
                f"{100 * (n - sum(x)) / n:.4f}%",
                f"{100 * (n - sum(y)) / n:.4f}%",
                f"{sum(y)} / {n}",
                str(sum(x) - sh),
                str(sum(y) - sh),
                str(sh),
            ]
            assert a.locator("#kpis b").all_text_contents() == expect, (
                t,
                s,
                k,
                expect,
                a.locator("#kpis b").all_text_contents(),
            )
            tot += 1

        for t in ["raw3", "bridge"]:
            a.select_option("#track", t)
            for s in ["loso", "cv", "hard", "review"]:
                a.select_option("#split", s)
                a.select_option("#act", "0")
                a.select_option("#type", "any")
                with (R / "results" / f"{t}_{s}_windows.csv").open() as f:
                    d = list(csv.DictReader(f))
                for k in a.locator("#new option").evaluate_all("e=>e.map(x=>x.value)"):
                    a.select_option("#new", k)
                    verify(d, k)
                a.select_option("#new", "Flex")
                a.select_option("#act", "7")
                verify([r for r in d if r["y"] in ["4", "5"]], "Flex")
                if s != "review":
                    a.click('button[data-person="5"]')
                    verify([r for r in d if r["subject"] == "5" and r["y"] in ["4", "5"]], "Flex")
                    a.click('button[data-person="5"]')
                a.select_option("#act", "0")
                a.select_option("#type", "fix")
                fixed = [r for r in d if r["y"] == r["Flex"] != r["Quartet"]]
                assert len(fixed) > 0 and a.locator("#list tr[data-id]").count() == len(fixed)
                if len(fixed) > 1:
                    a.click("#next")
                    a.click("#prev")
                a.wait_for_selector("#signal:enabled")
                assert a.locator("#trace svg").count() == 2 and a.locator("#micro svg").count() == 2
                for key in ["signal", "csv"]:
                    with a.expect_download() as job:
                        a.click("#" + key)
                    f = dest / f"{t}_{s}_{key}.csv"
                    job.value.save_as(f)
                    downloads += 1
                    with f.open() as stt:
                        tab = list(csv.reader(stt))
                    if key == "signal":
                        w = [list(map(float, r)) for r in tab]
                        assert len(w) == 150 and all(len(z) == 6 for z in w)
                        x = calc(w)
                        absmax = max(
                            absmax,
                            max(abs(j - k) for j, k in zip(x, a.evaluate("window.checkMicro"))),
                        )
                    else:
                        assert [r[0] for r in tab[1:]] == [r["row"] for r in fixed]
        a.click("#reset")
        a.set_viewport_size({"width": 390, "height": 844})
        a.wait_for_selector("#signal:enabled")
        a.screenshot(path=dest / "phone.png", full_page=True)
        width = a.evaluate("document.documentElement.scrollWidth")
        print(
            json.dumps(
                dict(
                    kpi_tests=tot,
                    downloads=downloads,
                    phone_width=width,
                    max_delta=absmax,
                    errors=errors,
                    network=network,
                )
            )
        )
        assert not errors and not network and width <= 391 and absmax < 1e-9
        b.close()


if __name__ == "__main__":
    run()
