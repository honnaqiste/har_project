"""Entry point. Frozen files are read-only. All fit and rendering outputs use new paths."""

import argparse
import os
import sys
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SRC = ROOT / "src"


def child(script, *args):
    cmd = [sys.executable, "-B", str(SRC / (script + ".py")), *map(str, args)]
    print(">", script, *args, flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def verify():
    from hashlib import sha256

    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    offline = ROOT / "OFFLINE.sha256"
    if offline.is_file():
        lines.extend(offline.read_text(encoding="utf8").splitlines())
    for line in lines:
        digest, name = line.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError("hash mismatch: " + name)
    print("Integrity:", len(lines))
    child("evidence", "--replay", "--out", R / "evidence")
    child("sensitivity", "--replay")
    child("audit")


def fresh(path):
    if path is None:
        raise SystemExit("Supply --out NEW_DIRECTORY")
    path = path.resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def compute(a):
    w = fresh(a.out)
    os.environ["HAR_WORK"] = str(w)
    (w / "inputs").mkdir()
    shutil.copy(ROOT / "inputs/subject_folds.csv", w / "inputs")
    for name in ["uci240.zip", "uci341.zip"]:
        src = (a.data or (ROOT / "inputs")) / name
        if src.is_file():
            shutil.copy(src, w / "inputs")
        elif a.data:
            raise FileNotFoundError(src)
    for script in ["prepare", "augment", "represent"]:
        child(script)
    child("train", a.jobs)
    result = w / "results"
    child("calibrate", w / "scores", result / "calibration", R / "evidence/windows.csv.gz")
    if a.models_only:
        return
    # Reuse only the reference OOF predictions and their segment IDs for retrospective analyses.
    shutil.copytree(R / "evidence", result / "evidence")
    child("mechanism", result)
    child("factorial", result / "factorial")
    child("matched", "--work", w, "--out", result / "matched", "--factorial", result / "factorial")
    child("stress", "--work", w, "--out", result / "stress", "--jobs", min(a.jobs, 2))
    child("transfer", result)
    child("noise", "--work", w, "--out", result / "noise", "--stress", result / "stress")
    child("cost", "--work", w, "--out", result / "cost")
    print("Rebuilt:", result)


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise SystemExit("Assertions required")
    for key in [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ]:
        os.environ[key] = "1"
    os.environ.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    os.environ.pop("HAR_WORK", None)
    # The optional libomp shipped in a macOS sklearn wheel can satisfy LightGBM.
    if sys.platform == "darwin":
        import sysconfig

        lib = Path(sysconfig.get_paths()["purelib"]) / "sklearn/.dylibs"
        if lib.is_dir() and "DYLD_FALLBACK_LIBRARY_PATH" not in os.environ:
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = (
                str(lib) + ":/opt/homebrew/lib:/usr/local/lib:/usr/lib"
            )
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for c in ["verify", "evaluate", "test"]:
        sub.add_parser(c)
    q = sub.add_parser("reproduce")
    q.add_argument("--out", required=True, type=Path)
    q.add_argument("--data", type=Path, help="folder with both UCI zip archives")
    q.add_argument("-j", "--jobs", type=int, choices=range(1, 5), default=2)
    q.add_argument("--models-only", action="store_true")
    q = sub.add_parser("compare")
    q.add_argument("--work", required=True, type=Path)
    q.add_argument("--upstream", type=Path, help="optional root of the original repository")
    q.add_argument("--models-only", action="store_true")
    q = sub.add_parser("predict")
    q.add_argument("--work", type=Path, help="use a fresh fit and its calibration")
    q.add_argument("--track", choices=["raw3", "bridge"], default="raw3")
    q.add_argument("--target", choices=[90, 95, 98, 99, 100], type=int, default=100)
    q.add_argument("--method", choices=["temp", "branch"], default="temp")
    d = q.add_mutually_exclusive_group(required=True)
    for k in ["window", "vector"]:
        d.add_argument("--" + k, type=Path)
    for k in ["figures", "dashboard", "reports"]:
        s = sub.add_parser(k)
        s.add_argument("--out", type=Path, required=True)
        if k == "reports":
            s.add_argument("--pdf", action="store_true")
    a = p.parse_args()
    if a.cmd == "verify":
        verify()
    elif a.cmd == "evaluate":
        verify()
        child("matched", "--replay", "--out", R / "matched", "--factorial", R / "factorial")
        child("stress", "--replay", "--out", R / "stress")
        for d in ["cost", "cost_repeat"]:
            child("cost", "--replay", "--out", R / d)
        child("noise", "--replay", "--out", R / "noise", "--stress", R / "stress")
        child("numeric_check")
    elif a.cmd == "test":
        subprocess.run(
            [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            check=True,
            cwd=ROOT,
        )
    elif a.cmd == "reproduce":
        compute(a)
    elif a.cmd == "compare":
        opt = ["--models-only"] if a.models_only else []
        if a.upstream:
            opt += ["--upstream", a.upstream.resolve()]
        child("check_fit", a.work.resolve(), *opt)
    elif a.cmd == "predict":
        folder = (a.work.resolve() / "models/0") if a.work else ROOT / "models"
        if not (folder / (a.track + "_gait.npz")).exists():
            p.error("Use full package or --work NEW_FIT after reproduce --models-only")
        params = (a.work.resolve() if a.work else ROOT) / "results/calibration/parameters.json"
        child(
            "infer",
            "--track",
            a.track,
            "--models",
            folder,
            "--parameters",
            params,
            "--window" if a.window else "--vector",
            (a.window or a.vector).resolve(),
            "--method",
            a.method,
            "--target",
            a.target,
        )
    elif a.cmd == "dashboard":
        child(
            "explore",
            "--evidence",
            R / "evidence",
            "--calibration",
            R / "calibration",
            "--out",
            fresh(a.out) / "EXPLORE.html",
        )
    elif a.cmd == "figures":
        child("figures", fresh(a.out))
    elif a.cmd == "reports":
        child("paper", fresh(a.out), *(["--pdf"] if a.pdf else []))


if __name__ == "__main__":
    main()
