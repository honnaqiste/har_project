"""Run all four studies, validate the outputs, then plot. No network access."""
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    for stage in ["study", "margin", "compression", "check", "figures"]:
        print(f"Running {stage}", flush=True)
        args = [sys.executable, "-u", str(Path(__file__).with_name(stage + ".py"))]
        if stage == "check":
            args.append("--full")
        subprocess.run(args, check=True)
