"""Optional offline browser audit. Requires Playwright and a local Chromium browser."""

from __future__ import annotations

import argparse
import csv
import io
import math
from pathlib import Path

from playwright.sync_api import sync_playwright


def load(results: Path, name: str):
    with (results / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def equal(row, actual, columns):
    for key, target in columns.items():
        if not math.isclose(float(row[key]), float(actual[target]), abs_tol=1e-8):
            raise ValueError(f"Mismatch in {key} vs {target}\n{row}\n{actual}")


def inspect(page, results):
    def click(selector):
        page.locator(selector).first.click()

    def export(selector, n):
        with page.expect_download() as pending:
            click(selector)
        dl = pending.value
        raw = dl.path().read_text(encoding="utf-8-sig")
        items = list(csv.DictReader(io.StringIO(raw)))
        assert len(items) == n and dl.suggested_filename.endswith(".csv")
        return items

    # Cross-check the same computations used to populate the page against the
    # independent Python evidence and calibration summaries.
    checks = {}
    browser = page.evaluate("""() => {
      const totals={};
      for(const [key,batch] of Object.entries(D)){
        if(!batch.models) continue;
        [s.track,s.split]=key.split('.');
        defaults(); begin();
        for(const [k,v] of Object.entries(summary)) totals[key+'.'+k]=v;
      }
      return totals;
    }""")
    records = load(results, "evidence/models.csv")
    assert len(browser) == len(records)
    for r in records:
        value = browser[".".join(r[k] for k in ["track", "split", "model"])]
        equal(
            r,
            value,
            {
                "n": "n",
                "errors": "errors",
                "acc": "acc",
                "macro_f1": "f1",
                "person_f1": "personF1",
                "sitstand": "ss",
            },
        )
    checks["model_rows"] = len(records)
    records = load(results, "evidence/pairs.csv")
    pairs = page.evaluate(
        """records => records.map(([track,split,base,target])=>{
       if(s.track!==track||s.split!==split){s.track=track;s.split=split;defaults();begin()}
       s.base=base;s.target=target;
       const corrected=count(rows,x=>status(x)==='corrected'),added=count(rows,x=>status(x)==='new');
       const text=deltaInterval();
       return {corrected,added,ci:text.includes('95%')};
    })""",
        [[r[k] for k in ["track", "split", "base", "model"]] for r in records],
    )
    for r, value in zip(records, pairs, strict=True):
        equal(r, value, {"corrected": "corrected", "introduced": "added"})
        assert value["ci"] is bool(r["low_pp"])
    checks["paired_rows"] = len(records)
    checks["paired_intervals"] = sum(a["ci"] for a in pairs)
    click("[data-mode=line]")
    cohort_names = {
        "all5_wrong": "all5",
        "sitstand": "ss",
        "svm_wrong": "svm",
        "svm_correct": "other",
        "overall": "all",
    }
    matches = load(results, "evidence/matched.csv")
    records = [r for r in matches if r["cohort"] in cohort_names]
    lineages = page.evaluate("""() => {
      const out={};
      for(const part of ['cv','review']){
        s.split=part;begin();
        for(const k of Object.keys(cohorts))out[part+'.'+k]=lineageSum(k);
      }
      return out;
    }""")
    for r in records:
        value = lineages[r["split"] + "." + cohort_names[r["cohort"]]]
        equal(
            r,
            value,
            {
                "n": "n",
                "eligible": "eligible",
                "excluded": "skip",
                "flex_correct": "ok",
                "flex_wrong": "fail",
                "soft_full_correct": "soft",
            },
        )
    checks["cohorts"] = len(records)
    assert page.locator("#tiles button").count() == 26
    click('#tiles button[data-value="1092"]')
    assert "不计入" in page.inner_text("#oneCase")
    click('#tiles button[data-value="2171"]')
    assert "真值为下楼" in page.inner_text("#oneCase") and "Flex_Far 上楼" in page.inner_text(
        "#oneCase"
    )
    archive = export("#exportCases", 26)
    assert sum(x["outcome"] == "fail" for x in archive) == 2
    page.select_option("#f_outcome", "skip")
    assert export("#exportCases", 1)[0]["row"] == "1092"
    click("[data-mode=cal]")
    policies = page.evaluate("""() => {
     const out={}, ece={};
     for(const track of ['raw3','bridge']){
       for(const part of ['cv','review']){
          s.track=track; s.split=part; begin();
          for(const k of ['raw','temp']) ece[track+'.'+part+'.'+k]=calBins(rows,k+'_conf').ece;
          for(const method of Object.keys(methods)){
             s.method=method;
             for(const t of targets)out[[track,part,method,t].join('.')]=budgetStats(rows,t);
          }
       }
     }
     return {out,ece};
    }""")
    records = load(results, "calibration/policy.csv")
    assert len(policies["out"]) == len(records)
    for r in records:
        value = policies["out"][".".join(r[k] for k in ["track", "split", "method", "target"])]
        equal(
            r,
            value,
            {
                "n": "n",
                "kept": "accepted",
                "coverage": "coverage",
                "errors": "missed",
                "deferred_correct": "sacrificed",
                "caught": "intercepted",
                "deferred": "deferred",
            },
        )
    checks["policies"] = len(records)
    for r in load(results, "calibration/summary.csv"):
        if r["method"] in ["Raw", "Temp"]:
            key = r["track"] + "." + r["split"] + "." + r["method"].lower()
            assert math.isclose(float(r["ece15"]), policies["ece"][key], abs_tol=1e-9)
    checks["ece"] = len(policies["ece"])
    click('#sourceSel [data-value="raw3"]')
    click('#partSel [data-value="cv"]')
    page.select_option("#method", "temp")
    click('#budget [data-value="95"]')
    assert "95.99%" in page.inner_text(".hero")
    assert export("#expCal", 5)[1]["missed"] == "18"
    export("#expCalPeople", 21)
    click("#highErr")
    cases = export("#exportCases", 10)
    assert all(float(x["temp_conf"]) >= 0.99 and x["pred"] != x["y"] for x in cases)
    page.select_option("#f_outcome", "accepted_ok")
    assert page.is_disabled("#exportCases")
    click("#clearCases")
    click("#next")
    assert "13–24" in page.inner_text(".page")
    click("#last")
    assert page.is_disabled("#next")
    click("#first")
    click("[data-mode=pair]")
    click('#sourceSel [data-value="raw3"]')
    click('#partSel [data-value="cv"]')
    click("#allModels")
    assert page.locator(".mstat").count() == 37
    assert len(export("#expPair", 37)) == 37
    click("#swap")
    assert page.input_value("#base") == "Flex_Far"
    click("#swap")
    page.select_option("#sort", "delta")
    people = export("#expPeople", 21)
    assert (people[0]["subject"], people[0]["reduction"]) == ("16", "63")
    click('.prow[data-value="16"]')
    assert page.input_value("#f_subject") == "16"
    click('.heat [data-value="4,5"]')
    cases = export("#exportCases", 24)
    assert all(x["y"] == "4" and x["pred_target"] == "5" for x in cases)
    click('#partSel [data-value="loso"]')
    assert "区间包含零" in page.inner_text("#matrix")
    click('#sourceSel [data-value="bridge"]')
    click('#partSel [data-value="hard"]')
    click('.prow[data-value="7"]')
    page.select_option("#f_status", "new")
    cases = export("#exportCases", page.evaluate("listRows.length"))
    assert cases and all(x["subject"] == "7" and x["status"] == "new" for x in cases)
    checks["downloads"] = 9
    checks["widths"] = []
    for width in [320, 390, 768, 986, 1280]:
        page.set_viewport_size({"width": width, "height": 860})
        for k in ["pair", "line", "cal"]:
            click("[data-mode=" + k + "]")
            assert page.evaluate("document.body.scrollWidth <= innerWidth"), (width, k)
        checks["widths"].append(width)
    return checks


def main():
    parser = argparse.ArgumentParser(
        description="Verify the standalone HTML against published results"
    )
    parser.add_argument("page", type=Path)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--chrome", type=Path, help="Optional Chrome or Chromium executable")
    cfg = parser.parse_args()
    with sync_playwright() as p:
        opt = {"executable_path": str(cfg.chrome)} if cfg.chrome else {"channel": "chrome"}
        browser = p.chromium.launch(headless=True, **opt)
        tab = browser.new_page(accept_downloads=True)
        tab.set_default_timeout(8000)
        errors = []
        tab.on("pageerror", lambda e: errors.append(str(e)))
        tab.on(
            "request",
            lambda r: errors.append(r.url) if r.url.startswith(("http:", "https:")) else None,
        )
        tab.context.set_offline(True)
        tab.goto(cfg.page.resolve().as_uri())
        report = inspect(tab, cfg.results)
        assert not errors, errors
        print("Verified offline", browser.version, report)
        browser.close()


if __name__ == "__main__":
    main()
