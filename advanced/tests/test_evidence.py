"""Fast standard library checks. No model fit or write access required."""

import csv
import gzip
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT_SRC = ROOT / "src"
sys.path.insert(0, str(ROOT_SRC if ROOT_SRC.is_dir() else ROOT))
import evidence as ev
import sensitivity as se

DATA = ROOT / "results" if (ROOT / "results").is_dir() else ROOT


def load(name, base="evidence"):
    path = DATA / base / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class TestEvidence(unittest.TestCase):
    def test_join_rejects_wrong_identity_or_prediction(self):
        for field in ("row", "subject", "y", "fold", "start0", "stop0", "LGB"):
            row = dict(
                row="1",
                subject="6",
                y="4",
                fold="2",
                start0="100",
                stop0="250",
                LGB="4",
                FlatAlign="4",
                FlatAug="4",
                Primary="5",
                Final="4",
                Nested2="4",
            )
            other = dict(row)
            other[field] = "3"
            with self.subTest(field=field), self.assertRaises(ValueError):
                ev.merge([row], [other], 4)

    def test_partial_overlap_not_accepted(self):
        with self.assertRaises(ValueError):
            ev.merge([dict(row="1")], [], 4)

    def test_nonoverlap_check(self):
        rows = [
            dict(
                row=str(i),
                subject="1",
                experiment="2",
                segment_start="0",
                segment_end="300",
                y="2",
                start0=str(i * 75),
                stop0=str(i * 75 + 150),
                offset_index=str(i),
            )
            for i in range(3)
        ]
        self.assertEqual(len(se.segments(rows)), 1)
        for k, v in (("start0", "149"), ("stop0", "299"), ("offset_index", "1")):
            with self.subTest(field=k), self.assertRaises(ValueError):
                se.segments(rows[:2] + [dict(rows[2], **{k: v})])

    def test_label_direction_and_dynamic_denominator(self):
        samples = [dict(y=a, m=b) for a, b in ("45", "54", "32", "14", "65", "11")]
        summary = ev.score(samples, "m")
        self.assertEqual(
            (
                summary["errors"],
                summary["sitstand"],
                summary["dynamic"],
                summary["dynamic_inner"],
                summary["other"],
            ),
            (5, 2, 2, 1, 1),
        )

    def test_subject_and_window_weighting_are_distinct(self):
        base = {1: dict(n=90, errors=9, macro_f1=0.90), 2: dict(n=10, errors=0, macro_f1=1.0)}
        new = {1: dict(n=90, errors=0, macro_f1=1.0), 2: dict(n=10, errors=1, macro_f1=0.90)}
        pair = ev.paired(base, new, False)
        self.assertEqual((pair["up"], pair["down"]), (1, 1))
        self.assertAlmostEqual(pair["delta_pp"], 8.0)
        self.assertAlmostEqual(pair["f1_pp"], 0.0)

    def test_original_shared_errors_include_ineligible_cases(self):
        rows = [r for r in load("lineage.csv.gz") if r["split"] == "review"]
        self.assertEqual(len(rows), 2947)
        wrong = [r for r in rows if r["SVM"] != r["y"]]
        self.assertEqual(len(wrong), 119)
        self.assertEqual(sum({r["SVM"], r["y"]} == {"4", "5"} for r in wrong), 77)
        whole = [r for r in rows if r["wrong_models"] == "5"]
        kept = [r for r in whole if r["eligible"] == "1"]
        self.assertEqual((len(whole), len(kept)), (26, 25))
        self.assertTrue(all(r["Soft"] != r["y"] for r in whole))
        self.assertEqual(sum(r["bridge_Flex_Far"] == r["y"] for r in kept), 23)
        self.assertTrue(all(not r["bridge_Flex_Far"] for r in whole if r["eligible"] == "0"))

    def test_no_rounding_for_99(self):
        table = {(r["track"], r["split"], r["model"]): r for r in load("models.csv")}
        near = table["raw3", "loso", "Nested7"]
        self.assertEqual((near["errors"], near["passed99"]), ("62", "0"))
        self.assertEqual(round(100 * float(near["acc"]), 2), 99.0)
        for r in table.values():
            self.assertEqual(100 * int(r["errors"]) < int(r["n"]), r["passed99"] == "1")

    def test_complementary_offsets(self):
        parts = [
            r
            for r in load("subsets.csv", "sensitivity")
            if r["kind"] == "offset" and r["split"] == "loso" and r["model"] == "Flex_Far"
        ]
        self.assertEqual(
            [(r["level"], r["n"], r["errors"]) for r in parts],
            [("0", "3251", "33"), ("1", "2940", "23")],
        )
        self.assertEqual(sum(int(x["errors"]) for x in parts), 56)


if __name__ == "__main__":
    unittest.main()
