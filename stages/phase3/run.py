"""Phase III reproducible entry point. 'all' uses a fresh output directory."""

from pathlib import Path
import argparse
from datetime import datetime
import os
import sys
import shutil
import subprocess
import sysconfig

ROOT = Path(__file__).resolve().parent


def setup():
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["PYTHONUTF8"] = "1"
    if sys.platform == "darwin":
        # Reuse the OpenMP runtime bundled by a standard scikit-learn wheel if available.
        p = Path(sysconfig.get_paths()["platlib"]) / "sklearn" / ".dylibs"
        if (p / "libomp.dylib").exists():
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = (
                str(p) + os.pathsep + os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            )
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Keep Python assertions enabled.")
    os.environ["PYTHONPATH"] = str(ROOT / "src")


def step(*args):
    print(">>", *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], cwd=ROOT, check=True)


def full():
    step("src/prepare.py")
    step("src/provenance.py")
    step("-m", "unittest", "discover", "-s", "tests", "-v")
    step("src/base.py")
    step("src/evaluate.py")
    step("src/stress_inputs.py")
    step("src/stress.py", "predict", "assemble", "summarize")
    step("src/explore.py")
    step("src/recover.py")
    step("src/supplement.py")
    step("src/verify.py")
    step("src/dashboard.py")
    step("src/plots.py")
    step("src/plots_stress.py")
    step("src/plot_strong.py")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "task",
        choices=["all", "verify", "test", "figures", "dashboard", "prepare", "predict", "_compute"],
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=int(os.environ.get("HAR_JOBS", "4")))
    p.add_argument("--input", type=Path)
    args = p.parse_args()
    setup()
    os.environ["HAR_JOBS"] = str(max(1, args.jobs))
    if args.task == "all":
        out = (args.out or ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
        if (
            out.is_relative_to(ROOT / "src")
            or out.is_relative_to(ROOT / "inputs")
            or out.is_relative_to(ROOT / "tests")
        ):
            raise ValueError("Choose an empty run location outside the input folders")
        out.mkdir(parents=True, exist_ok=False)
        for d in ["src", "tests", "inputs"]:
            shutil.copytree(
                ROOT / d, out / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        for path in ["run.py", "requirements.txt", "PROTOCOL.md", "EXPLORATION.md", "FEATURES.md"]:
            shutil.copy2(ROOT / path, out / path)
        print("New run:", out, flush=True)
        step(out / "run.py", "_compute")
    elif args.task == "_compute":
        if (ROOT / "results").exists():
            raise FileExistsError("Use all to run in a new folder")
        full()
    elif args.task == "test":
        step("-m", "unittest", "discover", "-s", "tests", "-v")
    elif args.task == "figures":
        step("src/plots.py")
        step("src/plots_stress.py")
        step("src/plot_strong.py")
    elif args.task == "predict":
        if args.input is None:
            p.error("--input path/to/window.csv required")
        step("src/predict.py", args.input.resolve())
    else:
        step("src/" + args.task + ".py")


if __name__ == "__main__":
    main()
