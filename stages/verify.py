"""Verify stages 3–7 and re-create the joint tables offline with Python 3.10+."""

import csv
import gzip
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

STAGES = Path(__file__).resolve().parent
ROOT = STAGES.parent
ADVANCED = ROOT / "advanced"


def check_manifest(folder):
    entries = (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in entries:
        digest, name = line.split("  ", 1)
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT)}")
    print(f"{folder.name}: {len(entries)} checksums OK", flush=True)


def content(path):
    data = path.read_bytes()
    return gzip.decompress(data) if path.suffix == ".gz" else data


def compare(actual, expected):
    files = {p.name for p in expected.iterdir() if p.is_file() and not p.name.startswith(".")}
    generated = {p.name for p in actual.iterdir() if p.is_file()}
    if files != generated:
        raise ValueError(f"File list changed in {expected.name}: {sorted(files ^ generated)}")
    for name in sorted(files):
        if content(actual / name) != content(expected / name):
            raise ValueError(f"Recomputed data differs: {expected.name}/{name}")
    return len(files)


def run(script, *args):
    subprocess.run([sys.executable, "-B", ADVANCED / "src" / script, *args], check=True)


def main():
    for i in range(3, 8):
        check_manifest(STAGES / f"phase{i}")
    check_manifest(ADVANCED)
    with tempfile.TemporaryDirectory(prefix="har23-") as tmp:
        evidence = Path(tmp) / "evidence"
        sensitivity = Path(tmp) / "sensitivity"
        run("evidence.py", "--archive", STAGES, "--upstream", ROOT, "--out", evidence)
        run("sensitivity.py", "--evidence", evidence, "--out", sensitivity)
        count = compare(evidence, ADVANCED / "results/evidence")
        count += compare(sensitivity, ADVANCED / "results/sensitivity")
        with (evidence / "sources.csv").open(encoding="utf-8-sig", newline="") as f:
            sources = sum(1 for _ in csv.DictReader(f))
        print(f"OK: {sources} source tables, {count} reproduced files match the archive.")


if __name__ == "__main__":
    main()
