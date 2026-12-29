"""CLI for verification, independent reruns, locked evaluation and publication."""

import argparse
import os
import subprocess
import sys
import hashlib
import urllib.request
import shutil
from pathlib import Path

R = Path(__file__).resolve().parent
os.chdir(R)
PY = sys.executable
NN = os.environ.get("HAR_NEURAL_PYTHON", PY)
for k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[k] = "1"
os.environ.update(
    PYTHONDONTWRITEBYTECODE="1",
    PYTHONHASHSEED="0",
    TABPFN_DISABLE_TELEMETRY="1",
    HF_HUB_DISABLE_TELEMETRY="1",
)
os.environ.setdefault("MPLCONFIGDIR", str(R / "cache" / "mpl"))
os.environ.setdefault("PFN_DIR", str(R / "cache"))
os.environ["PYTHONPATH"] = str(R / "src")
WEIGHT = "tabpfn-v2.5-classifier-v2.5_default.ckpt"
URL = (
    "https://huggingface.co/prior-labs/tabpfn_2_5/resolve/6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b/"
    + WEIGHT
)
SHA = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"


def call(script, *arg, py=PY, **env):
    e = {**os.environ, **env}
    if sys.platform == "darwin":
        dirs = list(
            (Path(py).absolute().parent.parent / "lib").glob(
                "python*/site-packages/sklearn/.dylibs"
            )
        )
        if dirs:
            e["DYLD_FALLBACK_LIBRARY_PATH"] = str(dirs[0])
    print(">", Path(py).name, script, *arg, flush=True)
    subprocess.run([py, script, *map(str, arg)], check=True, env=e)


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def verify(file):
    for row in file.read_text().splitlines():
        h, path = row.split("  ", 1)
        if checksum(R / path) != h:
            raise ValueError("hash mismatch " + path)
    print("verified", file, len(file.read_text().splitlines()))


def weights(download):
    p = Path(os.environ["PFN_DIR"]) / WEIGHT
    p.parent.mkdir(parents=True, exist_ok=True)
    if download and not p.exists():
        temp = p.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=480) as src, open(temp, "wb") as out:
            shutil.copyfileobj(src, out)
        if checksum(temp) != SHA:
            raise ValueError("model weights differ")
        temp.replace(p)
    if not p.exists() or checksum(p) != SHA:
        raise ValueError("Set PFN_DIR or read README and run python run.py weights")


def build(stage, n, refresh):
    for t in ("raw3", "bridge"):
        args = [t, stage, "--workers", n] + (["--refresh"] if refresh else [])
        for k in ["reference", "mkl", "metric", "regular", "coupling", "focus", "alternate"]:
            call("src/" + k + ".py", *args)
        args[1] = "outer" if stage == "cv" else "review"
        for k in ["trees", "plain", "ablate"]:
            call("src/" + k + ".py", *args)
        for g in ["deep", "ft"]:
            call("src/neural.py", *args, py=NN, NN_GROUP=g)
        for k in ["pfn", "featuresel"]:
            call("src/" + k + ".py", *args, py=NN)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=[
            "check",
            "weights",
            "prepare",
            "dev",
            "review",
            "repeat",
            "export",
            "analysis",
            "publish",
            "pdf",
            "test",
            "all",
        ],
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--refresh",
        action="store_true",
        help="redo the main model banks, use a fresh copy to discard repeat caches",
    )
    a = p.parse_args()
    task = a.mode
    if task == "check":
        verify(R / "SHA256SUMS")
        return
    if task == "weights":
        weights(True)
        return
    if task in ("all", "dev", "review"):
        weights(False)
    for name in ["cache", "results", "validation", "models", "figures", "examples"]:
        (R / name).mkdir(exist_ok=True)
    if task in ("prepare", "all"):
        verify(R / "inputs/plan.sha256")
        for script in ("prepare", "augment"):
            call("src/" + script + ".py")
        call("src/spectrum.py", "train")
    if task in ("dev", "all"):
        build("cv", a.workers, a.refresh)
        call("src/choose.py", "raw3", "bridge")
        files = ["results/" + t + "_lock.json" for t in ["raw3", "bridge"]]
        (R / "validation/development.sha256").write_text(
            "".join(checksum(R / f) + "  " + f + "\n" for f in files)
        )
    if task in ("review", "all"):
        verify(R / "validation/development.sha256")
        call("-c", 'from choose import load_lock; load_lock("raw3"); load_lock("bridge")')
        call("src/spectrum.py", "test")
        build("review", a.workers, a.refresh)
    if task in ("repeat", "all"):
        call("src/repeat.py", "--workers", a.workers)
        call("src/repeat.py", "--workers", a.workers, "--original")
    if task in ("export", "all"):
        for t in ("raw3", "bridge"):
            for flag in ([], ["--original"]):
                call("src/predict.py", "--track", t, "--export", *flag)
    if task in ("analysis", "all"):
        call("src/evaluate.py")
        call("src/validate.py")
    if task in ("test", "all"):
        call("-m", "unittest", "discover", "-s", "tests", "-v")
    if task in ("publish", "all"):
        for k in ["plots", "paper", "dashboard"]:
            call("src/" + k + ".py")
    if task == "pdf":
        call("src/print_report.py", py=os.environ.get("HAR_PRINT_PYTHON", PY))


if __name__ == "__main__":
    main()
