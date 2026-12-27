"""Portable control script. Verify or use trained models offline; train in a clean copy."""

import argparse
import subprocess
import sys
import os
import hashlib
from pathlib import Path

R = Path(__file__).resolve().parent
os.chdir(R)
for k in ["MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[k] = "1"
os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(R / "src"))
os.environ.setdefault("MPLCONFIGDIR", str(R / "cache/mpl"))


def digest(f):
    with open(f, "rb") as stream:
        return (
            hashlib.file_digest(stream, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else hashlib.sha256(stream.read()).hexdigest()
        )


def verify(f):
    rows = Path(f).read_text().splitlines()
    for row in rows:
        h, name = row.split("  ", 1)
        if digest(name) != h:
            raise RuntimeError("Different file " + name)
    print("verified", f, len(rows), flush=True)


def call(name, *args, py=sys.executable):
    e = os.environ.copy()
    if sys.platform == "darwin":
        libs = list(
            (Path(py).absolute().parent.parent / "lib").glob(
                "python*/site-packages/sklearn/.dylibs"
            )
        )
        if libs:
            e["DYLD_FALLBACK_LIBRARY_PATH"] = str(libs[0])
    path = name if name.startswith("-") else "src/" + name + ".py"
    print(">", path, *args, flush=True)
    subprocess.run([py, path, *map(str, args)], check=True, env=e)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task",
        choices=[
            "check",
            "prepare",
            "dev",
            "review",
            "repeat",
            "ablation",
            "noise",
            "export",
            "analysis",
            "test",
            "publish",
            "pdf",
            "all",
        ],
    )
    parser.add_argument("--workers", type=int, default=2)
    arg = parser.parse_args()

    def do(k):
        return arg.task in [k, "all"]

    if arg.task == "check":
        verify("SHA256SUMS")
        return
    for d in ("models", "results", "figures", "examples", "cache", "validation"):
        (R / d).mkdir(exist_ok=True)

    def fits(parts, stage):
        for name in parts.split():
            for t in ("raw3", "bridge"):
                call(
                    name,
                    t,
                    stage,
                    "--workers",
                    min(arg.workers, 1 if name in ["qflat", "single"] else 3),
                )

    if do("prepare"):
        verify("inputs/plan.sha256")
        call("prepare")
        call("spectrum", "train")
        call("augment")
        for name in ("micro", "extras", "delta", "scales"):
            call(name, "train")
        call("shift")
    if do("dev"):
        fits("baseline qflat single", "outer")
        fits("first", "cv")
        call("third", arg.workers)
        fits("domain tune resample", "cv")
        fits("screen delta scales", "outer")
        call("selection")
    if do("review"):
        verify("validation/development.sha256")
        call("-c", 'from selection import verify; verify("raw3"); verify("bridge")')
        for name in ("spectrum", "micro", "delta"):
            call(name, "test")
        fits("baseline first domain tune resample qflat single", "review")
    if do("ablation"):
        fits("ablation", "outer")
    if do("noise"):
        call("noise", arg.workers)
    if do("repeat"):
        call("repeat", arg.workers)
    if do("export"):
        for t in ("raw3", "bridge"):
            call("export", t)
    if do("analysis"):
        for name in ("analysis", "diagnostics", "matched", "validation"):
            call(name)
    if do("test"):
        call("-m", "unittest", "discover", "-s", "tests", "-v")
    if do("publish"):
        for name in ("plots", "dashboard", "paper"):
            call(name)
    if arg.task == "pdf":
        call("print_report", py=os.environ.get("HAR_PRINT_PYTHON", sys.executable))


if __name__ == "__main__":
    main()
