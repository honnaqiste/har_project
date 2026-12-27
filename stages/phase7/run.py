"""HAR 23 / 07. Rebuild or inspect a standalone snapshot."""

import os
import sys
import subprocess
import argparse
import shlex
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "prepare": [
        "prepare",
        "spectrum train",
        "augment",
        "micro train",
        "delta train",
        "shift",
        "paths train",
        "probes train",
        "base rotate @",
    ],
    "controls": ["base one @ cv loso hard seeds groups", "base ref @ cv loso hard groups"],
    "explore": [
        "primary @",
        "trials @",
        "contrast",
        "sensors @",
        "subjects @",
        "angles @",
        "refine @",
        "stride @",
        "still train @",
        "pairing",
        "routes @ cv inner",
        "panel @",
        "strength @",
        "lock",
    ],
    "evaluate": [
        "routes @ loso hard seeds groups",
        "external @ cv inner loso hard seeds groups leaveinner",
    ],
    "review": [k + " test" for k in ("spectrum", "micro", "delta", "paths", "probes", "still")]
    + [
        "base one @ review",
        "base ref @ review",
        "routes @ review",
        "external @ review",
        "replay",
        "challenge",
    ],
    "summarize": ["results7", "proof", "diagnose", "wavecase", "addback @", "influence @"],
    "present": ["plots", "dashboard", "paper"],
    "pdf": ["print_report"],
    "webcheck": ["webtest"],
}


def cli():
    p = argparse.ArgumentParser(description="第七阶段复现与复核")
    p.add_argument(
        "task", choices=["verify", "all", "check", "new"] + list(STEPS), nargs="?", default="verify"
    )
    p.add_argument("-j", "--jobs", type=int, default=2, choices=range(1, 9))
    p.add_argument("--destination", type=Path, help="new 模式使用未占用的输出目录")
    a = p.parse_args()
    if a.task == "new":
        if not a.destination:
            p.error("new 需 --destination 选项")
        d = a.destination.resolve()
        d.mkdir(parents=True, exist_ok=False)
        for name in ["inputs", "src", "tests"]:
            shutil.copytree(ROOT / name, d / name, ignore=shutil.ignore_patterns("__pycache__"))
        for name in [
            "run.py",
            "audit.py",
            "PROTOCOL.md",
            "DYNAMIC.md",
            "requirements.txt",
            "requirements-mac-arm64-py312.txt",
        ]:
            shutil.copy2(ROOT / name, d / name)
        for name in ("validation", "cache", "figures", "results", "examples", "models"):
            (d / name).mkdir()
        for f in ["first.sha256", "dynamic.sha256", "locked.sha256"]:
            shutil.copy2(ROOT / "validation" / f, d / "validation" / f)
        print("Created", d)
        return
    env = os.environ.copy()
    for k in [
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    ]:
        env[k] = "1"
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")

    def run(f, params, exe=sys.executable):
        print(">", f, *params, flush=True)
        subprocess.run([exe, str(ROOT / f)] + params, cwd=ROOT, env=env, check=True)

    if a.task == "verify":
        return run("audit.py", [])
    if a.task == "check":
        return run("tests/test_phase7.py", [])
    for stage, items in STEPS.items():
        if a.task != stage and not (a.task == "all" and stage not in ("pdf", "webcheck")):
            continue
        for task in items:
            name, *args = shlex.split(task.replace("@", str(a.jobs)))
            exe = (
                env.get("HAR_PRINT_PYTHON", sys.executable)
                if stage in ["pdf", "webcheck"]
                else sys.executable
            )
            run("src/" + name + ".py", args, exe)
    if a.task == "all":
        run("audit.py", [])
        run("tests/test_phase7.py", [])


if __name__ == "__main__":
    cli()
