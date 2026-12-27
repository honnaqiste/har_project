"""One entry point for archived verification, inference and fresh, isolated experiments."""

from pathlib import Path
import os
import argparse
import sys
import hashlib
import shutil
import subprocess
import importlib.util
import tempfile

ROOT = Path(__file__).resolve().parent


def env():
    e = os.environ.copy()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        e[name] = "1"
    e.update(PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    if sys.platform == "darwin":
        spec = importlib.util.find_spec("sklearn")
        if spec:
            loc = Path(spec.origin).parent / ".dylibs"
            if (loc / "libomp.dylib").is_file():
                old = e.get("DYLD_FALLBACK_LIBRARY_PATH", "")
                e["DYLD_FALLBACK_LIBRARY_PATH"] = str(loc) + (os.pathsep + old if old else "")
    return e


def run(root, script, *args):
    cmd = [sys.executable, str(root / "src" / f"{script}.py"), *map(str, args)]
    print("→", script, *args, flush=True)
    subprocess.run(cmd, check=True, env=env(), cwd=root)


def fresh(where):
    where = where.resolve()
    where.mkdir(parents=True, exist_ok=False)
    for name in ("inputs", "src", "tests", "examples"):
        shutil.copytree(
            ROOT / name, where / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for glob in ("*.md", "requirements*.txt", "run.py", "pyproject.toml"):
        for f in ROOT.glob(glob):
            shutil.copy2(f, where / f.name)
    return where


def check(root):
    file = root / "SHA256SUMS"
    if file.exists():
        items = file.read_text().splitlines()
        for line in items:
            h, name = line.split("  ", 1)
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != h:
                raise ValueError(name)
        print(len(items), "checksums OK")


def all_steps(where, workers, figures):
    root = fresh(where)
    run(root, "prepare")
    for track in ("raw3", "bridge"):
        for goal in ["models", "metric", "geometry", "rotation", "refine", "flat"]:
            run(
                root,
                goal,
                track,
                "outer" if goal == "flat" else "cv",
                "--workers",
                min(2, workers) if goal == "flat" else workers,
            )
        run(root, "selectors_har", track)
        run(root, "advance", track, "freeze")
    for track in ("raw3", "bridge"):
        for goal in ["models", "metric", "geometry", "rotation", "refine", "flat"]:
            run(root, goal, track, "review", "--workers", 1)
        run(root, "advance", track, "review")
        run(root, "predict", "--track", track, "--export")
    run(root, "loso", "--workers", min(2, workers))
    run(root, "evaluate")
    run(root, "stability", "--workers", min(2, workers))
    run(root, "evidence")
    run(root, "verify", "--replay", "--fresh")
    run(root, "dashboard")
    if figures:
        run(root, "plots")
    print("Independent output:", root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action", choices=["verify", "replay", "all", "refit", "predict", "figures", "checksums"]
    )
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--without-figures", action="store_true")
    p.add_argument("--track", choices=["raw3", "bridge"], default="raw3")
    arg = p.add_mutually_exclusive_group()
    arg.add_argument("--features", type=Path)
    arg.add_argument("--window", type=Path)
    a = p.parse_args()
    if a.action in ["verify", "replay", "checksums"]:
        check(ROOT)
        if a.action != "checksums":
            run(ROOT, "verify", *(["--replay"] if a.action == "replay" else []))
    elif a.action == "predict":
        if a.features or a.window:
            kind, path = ("--features", a.features) if a.features else ("--window", a.window)
            run(ROOT, "predict", "--track", a.track, kind, path.resolve())
        else:
            p.error("Choose --window or --features")
    elif a.action == "refit":
        if not a.out or a.workers < 1:
            p.error("Use --out NEW_DIRECTORY and a positive worker count")
        child = fresh(a.out)
        run(child, "prepare")
        run(child, "reproduce_final", ROOT / "results", "--workers", a.workers)
    elif a.action == "all":
        if not a.out or a.workers < 1:
            p.error("Use --out NEW_DIRECTORY and a positive worker count")
        all_steps(a.out, a.workers, not a.without_figures)
    else:
        if not a.out:
            p.error("Use --out NEW_DIRECTORY")
        dest = a.out.resolve()
        dest.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory() as folder:
            w = Path(folder)
            (w / "src").mkdir()
            shutil.copy2(ROOT / "src/plots.py", w / "src/plots.py")
            shutil.copytree(ROOT / "results", w / "results")
            shutil.copytree(ROOT / "examples", w / "examples")
            run(w, "plots")
            shutil.copytree(w / "figures", dest, dirs_exist_ok=True)


if __name__ == "__main__":
    main()
